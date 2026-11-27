#pragma once

#include <algorithm>
#include <bit>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>
#include "curb/core/compact_event.hpp"

namespace curb {

// 16-byte aligned order book level: 4 levels fit in a single 64-byte cpu cache line
struct alignas(16) FlatLevel {
    uint32_t quantity{0};     // aggregated volume at this tick
    uint32_t order_count{0};  // number of resting orders at this tick
    uint64_t reserved{0};     // padding for 16-byte alignment and future flags
};

static_assert(sizeof(FlatLevel) == 16, "FlatLevel must be exactly 16 bytes");
static_assert(alignof(FlatLevel) == 16, "FlatLevel must be 16-byte aligned");

// contiguous tick-indexed order book with o(1) bitset bbo maintenance
class FlatOrderBook {
public:
    static constexpr int32_t NO_TICK = std::numeric_limits<int32_t>::min();
    static constexpr int64_t kMaxTickSpan = 4'194'304;

private:
    // 2-level hierarchical uint64_t occupancy bitset covering up to 4M+ levels in o(1)
    struct OccupancyBitset {
        size_t num_bits_{0};
        std::vector<uint64_t> l0_; // leaf words: 64 ticks per word
        std::vector<uint64_t> l1_; // summary words: 64 l0 words (4096 ticks) per word

        void init(size_t n_bits) {
            num_bits_ = n_bits;
            size_t l0_words = (n_bits + 63) >> 6;
            size_t l1_words = (l0_words + 63) >> 6;
            l0_.assign(l0_words, 0ULL);
            l1_.assign(l1_words, 0ULL);
        }

        void clear() noexcept {
            std::fill(l0_.begin(), l0_.end(), 0ULL);
            std::fill(l1_.begin(), l1_.end(), 0ULL);
        }

        inline void set(size_t idx) noexcept {
            size_t w0 = idx >> 6;
            l0_[w0] |= (1ULL << (idx & 63));
            size_t w1 = w0 >> 6;
            l1_[w1] |= (1ULL << (w0 & 63));
        }

        inline void reset(size_t idx) noexcept {
            size_t w0 = idx >> 6;
            l0_[w0] &= ~(1ULL << (idx & 63));
            if (l0_[w0] == 0ULL) {
                size_t w1 = w0 >> 6;
                l1_[w1] &= ~(1ULL << (w0 & 63));
            }
        }

        // find highest set bit strictly below idx (used when best bid clears)
        inline bool find_prev(size_t idx, size_t& out_idx) const noexcept {
            if (idx == 0 || l0_.empty()) return false;
            size_t cur = idx - 1;
            size_t w0 = cur >> 6;
            unsigned bit = static_cast<unsigned>(cur & 63);
            // mask out bits above `bit` without ub shift by 64
            uint64_t mask = (~0ULL) >> (63U - bit);
            uint64_t w = l0_[w0] & mask;
            if (w != 0ULL) {
                out_idx = (w0 << 6) + static_cast<size_t>(63 - std::countl_zero(w));
                return true;
            }
            size_t w1 = w0 >> 6;
            unsigned b1 = static_cast<unsigned>(w0 & 63);
            if (b1 > 0U) {
                uint64_t m1 = (1ULL << b1) - 1ULL;
                uint64_t sw = l1_[w1] & m1;
                if (sw != 0ULL) {
                    size_t pw0 = (w1 << 6) + static_cast<size_t>(63 - std::countl_zero(sw));
                    out_idx = (pw0 << 6) + static_cast<size_t>(63 - std::countl_zero(l0_[pw0]));
                    return true;
                }
            }
            for (size_t pw1 = w1; pw1-- > 0;) {
                uint64_t sw = l1_[pw1];
                if (sw != 0ULL) {
                    size_t pw0 = (pw1 << 6) + static_cast<size_t>(63 - std::countl_zero(sw));
                    out_idx = (pw0 << 6) + static_cast<size_t>(63 - std::countl_zero(l0_[pw0]));
                    return true;
                }
            }
            return false;
        }

        // find lowest set bit strictly above idx (used when best ask clears)
        inline bool find_next(size_t idx, size_t& out_idx) const noexcept {
            if (idx + 1 >= num_bits_ || l0_.empty()) return false;
            size_t cur = idx + 1;
            size_t w0 = cur >> 6;
            unsigned bit = static_cast<unsigned>(cur & 63);
            uint64_t mask = (~0ULL) << bit;
            uint64_t w = l0_[w0] & mask;
            if (w != 0ULL) {
                out_idx = (w0 << 6) + static_cast<size_t>(std::countr_zero(w));
                return out_idx < num_bits_;
            }
            size_t w1 = w0 >> 6;
            unsigned b1 = static_cast<unsigned>(w0 & 63);
            if (b1 < 63U) {
                uint64_t m1 = (~0ULL) << (b1 + 1U);
                uint64_t sw = l1_[w1] & m1;
                if (sw != 0ULL) {
                    size_t nw0 = (w1 << 6) + static_cast<size_t>(std::countr_zero(sw));
                    out_idx = (nw0 << 6) + static_cast<size_t>(std::countr_zero(l0_[nw0]));
                    return out_idx < num_bits_;
                }
            }
            for (size_t nw1 = w1 + 1; nw1 < l1_.size(); ++nw1) {
                uint64_t sw = l1_[nw1];
                if (sw != 0ULL) {
                    size_t nw0 = (nw1 << 6) + static_cast<size_t>(std::countr_zero(sw));
                    out_idx = (nw0 << 6) + static_cast<size_t>(std::countr_zero(l0_[nw0]));
                    return out_idx < num_bits_;
                }
            }
            return false;
        }
    };

    int32_t min_tick_{0};
    int32_t max_tick_{0};
    int32_t best_bid_tick_{NO_TICK};
    int32_t best_ask_tick_{NO_TICK};
    bool has_bid_{false};
    bool has_ask_{false};
    std::vector<FlatLevel> bid_levels_;
    std::vector<FlatLevel> ask_levels_;
    OccupancyBitset bid_occ_;
    OccupancyBitset ask_occ_;

    static inline bool is_valid_side(CompactSide side) noexcept {
        return side == CompactSide::Buy || side == CompactSide::Sell;
    }

    inline size_t tick_to_index(int32_t tick) const noexcept {
        return static_cast<size_t>(static_cast<int64_t>(tick) - static_cast<int64_t>(min_tick_));
    }

    inline int32_t index_to_tick(size_t idx) const noexcept {
        return static_cast<int32_t>(static_cast<int64_t>(min_tick_) + static_cast<int64_t>(idx));
    }

    inline bool is_valid_tick(int32_t tick) const noexcept {
        return !bid_levels_.empty() && tick >= min_tick_ && tick <= max_tick_;
    }

public:
    // initialize contiguous tick buffers across statutory price limits
    void init_bounds(int32_t min_tick, int32_t max_tick) {
        if (min_tick > max_tick) {
            std::swap(min_tick, max_tick);
        }
        int64_t span = static_cast<int64_t>(max_tick) - static_cast<int64_t>(min_tick) + 1;
        if (span <= 0 || span > kMaxTickSpan) {
            throw std::invalid_argument("FlatOrderBook: tick span exceeds kMaxTickSpan");
        }
        min_tick_ = min_tick;
        max_tick_ = max_tick;
        size_t count = static_cast<size_t>(span);
        bid_levels_.assign(count, FlatLevel{});
        ask_levels_.assign(count, FlatLevel{});
        bid_occ_.init(count);
        ask_occ_.init(count);
        best_bid_tick_ = NO_TICK;
        best_ask_tick_ = NO_TICK;
        has_bid_ = false;
        has_ask_ = false;
    }

    // set absolute level volume and order count
    void set_level(CompactSide side, int32_t price_tick, uint32_t qty, uint32_t order_count) noexcept {
        if (!is_valid_side(side) || !is_valid_tick(price_tick)) return;
        size_t idx = tick_to_index(price_tick);
        auto& target = (side == CompactSide::Buy) ? bid_levels_ : ask_levels_;
        target[idx].quantity = qty;
        target[idx].order_count = order_count;

        if (qty > 0) {
            if (side == CompactSide::Buy) {
                bid_occ_.set(idx);
                if (!has_bid_ || price_tick > best_bid_tick_) {
                    best_bid_tick_ = price_tick;
                    has_bid_ = true;
                }
            } else {
                ask_occ_.set(idx);
                if (!has_ask_ || price_tick < best_ask_tick_) {
                    best_ask_tick_ = price_tick;
                    has_ask_ = true;
                }
            }
        } else {
            clear_level(side, price_tick);
        }
    }

    // apply incremental volume and order count delta with uint32 saturation
    void apply_delta(CompactSide side, int32_t price_tick, int32_t qty_delta, int32_t order_delta) noexcept {
        if (!is_valid_side(side) || !is_valid_tick(price_tick)) return;
        size_t idx = tick_to_index(price_tick);
        auto& target = (side == CompactSide::Buy) ? bid_levels_ : ask_levels_;

        constexpr int64_t kMaxU32 = static_cast<int64_t>(std::numeric_limits<uint32_t>::max());
        int64_t new_qty = std::clamp<int64_t>(static_cast<int64_t>(target[idx].quantity) + qty_delta, 0, kMaxU32);
        int64_t new_orders = std::clamp<int64_t>(static_cast<int64_t>(target[idx].order_count) + order_delta, 0, kMaxU32);

        target[idx].quantity = static_cast<uint32_t>(new_qty);
        target[idx].order_count = static_cast<uint32_t>(new_orders);

        if (target[idx].quantity == 0) {
            clear_level(side, price_tick);
        } else if (side == CompactSide::Buy) {
            bid_occ_.set(idx);
            if (!has_bid_ || price_tick > best_bid_tick_) {
                best_bid_tick_ = price_tick;
                has_bid_ = true;
            }
        } else {
            ask_occ_.set(idx);
            if (!has_ask_ || price_tick < best_ask_tick_) {
                best_ask_tick_ = price_tick;
                has_ask_ = true;
            }
        }
    }

    // clear level and advance bbo via o(1) hierarchical bitset lookup
    void clear_level(CompactSide side, int32_t price_tick) noexcept {
        if (!is_valid_side(side) || !is_valid_tick(price_tick)) return;
        size_t idx = tick_to_index(price_tick);
        auto& target = (side == CompactSide::Buy) ? bid_levels_ : ask_levels_;
        target[idx] = FlatLevel{};

        if (side == CompactSide::Buy) {
            bid_occ_.reset(idx);
            if (has_bid_ && price_tick == best_bid_tick_) {
                size_t next_idx = 0;
                if (bid_occ_.find_prev(idx, next_idx)) {
                    best_bid_tick_ = index_to_tick(next_idx);
                    has_bid_ = true;
                } else {
                    best_bid_tick_ = NO_TICK;
                    has_bid_ = false;
                }
            }
        } else {
            ask_occ_.reset(idx);
            if (has_ask_ && price_tick == best_ask_tick_) {
                size_t next_idx = 0;
                if (ask_occ_.find_next(idx, next_idx)) {
                    best_ask_tick_ = index_to_tick(next_idx);
                    has_ask_ = true;
                } else {
                    best_ask_tick_ = NO_TICK;
                    has_ask_ = false;
                }
            }
        }
    }

    [[nodiscard]] uint32_t volume_at_tick(CompactSide side, int32_t price_tick) const noexcept {
        if (!is_valid_side(side) || !is_valid_tick(price_tick)) return 0;
        const auto& target = (side == CompactSide::Buy) ? bid_levels_ : ask_levels_;
        return target[tick_to_index(price_tick)].quantity;
    }

    [[nodiscard]] uint32_t orders_at_tick(CompactSide side, int32_t price_tick) const noexcept {
        if (!is_valid_side(side) || !is_valid_tick(price_tick)) return 0;
        const auto& target = (side == CompactSide::Buy) ? bid_levels_ : ask_levels_;
        return target[tick_to_index(price_tick)].order_count;
    }

    [[nodiscard]] bool has_bid() const noexcept { return has_bid_; }
    [[nodiscard]] bool has_ask() const noexcept { return has_ask_; }
    [[nodiscard]] bool is_crossed() const noexcept {
        return has_bid_ && has_ask_ && best_bid_tick_ >= best_ask_tick_;
    }

    [[nodiscard]] int32_t best_bid_tick() const noexcept { return best_bid_tick_; }
    [[nodiscard]] int32_t best_ask_tick() const noexcept { return best_ask_tick_; }

    [[nodiscard]] std::optional<int64_t> spread_ticks() const noexcept {
        if (!has_bid_ || !has_ask_) return std::nullopt;
        return static_cast<int64_t>(best_ask_tick_) - static_cast<int64_t>(best_bid_tick_);
    }

    [[nodiscard]] std::optional<double> mid_tick() const noexcept {
        if (!has_bid_ || !has_ask_) return std::nullopt;
        return (static_cast<double>(best_bid_tick_) + static_cast<double>(best_ask_tick_)) * 0.5;
    }

    void clear() noexcept {
        std::fill(bid_levels_.begin(), bid_levels_.end(), FlatLevel{});
        std::fill(ask_levels_.begin(), ask_levels_.end(), FlatLevel{});
        bid_occ_.clear();
        ask_occ_.clear();
        best_bid_tick_ = NO_TICK;
        best_ask_tick_ = NO_TICK;
        has_bid_ = false;
        has_ask_ = false;
    }

    [[nodiscard]] uint32_t best_bid_volume() const noexcept {
        return has_bid_ ? volume_at_tick(CompactSide::Buy, best_bid_tick_) : 0;
    }

    [[nodiscard]] uint32_t best_ask_volume() const noexcept {
        return has_ask_ ? volume_at_tick(CompactSide::Sell, best_ask_tick_) : 0;
    }

    [[nodiscard]] int32_t min_tick() const noexcept { return min_tick_; }
    [[nodiscard]] int32_t max_tick() const noexcept { return max_tick_; }
    [[nodiscard]] bool is_initialized() const noexcept { return !bid_levels_.empty(); }
};

} // namespace curb
