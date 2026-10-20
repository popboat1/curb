#pragma once

#include <vector>
#include <cstdint>
#include <algorithm>
#include <utility>
#include "curb/core/compact_event.hpp"

namespace curb {

// 16-byte aligned order book level: 4 levels fit exactly in a single 64-byte cpu cache line
struct alignas(16) FlatLevel {
    uint32_t quantity{0};       // aggregated volume at this tick
    uint32_t order_count{0};   // number of resting orders at this tick
    uint64_t reserved{0};      // padding for 16-byte alignment and future flags
};

static_assert(sizeof(FlatLevel) == 16, "FlatLevel must be exactly 16 bytes");
static_assert(alignof(FlatLevel) == 16, "FlatLevel must be 16-byte aligned");

// contiguous tick-indexed order book providing o(1) updates without dynamic tree nodes
class FlatOrderBook {
private:
    int32_t min_tick_{0};
    int32_t max_tick_{0};
    int32_t best_bid_tick_{-1};
    int32_t best_ask_tick_{-1};
    std::vector<FlatLevel> bid_levels_; // contiguous array for bids
    std::vector<FlatLevel> ask_levels_; // contiguous array for asks

    // map discrete price tick to internal contiguous vector index
    inline size_t tick_to_index(int32_t tick) const noexcept {
        return static_cast<size_t>(tick - min_tick_);
    }

    // verify tick lies within pre-allocated boundaries
    inline bool is_valid_tick(int32_t tick) const noexcept {
        return tick >= min_tick_ && tick <= max_tick_;
    }

public:
    // initialize contiguous tick buffers across statutory price limits
    void init_bounds(int32_t min_tick, int32_t max_tick) {
        if (min_tick > max_tick) {
            std::swap(min_tick, max_tick);
        }
        min_tick_ = min_tick;
        max_tick_ = max_tick;
        size_t count = static_cast<size_t>(max_tick_ - min_tick_ + 1);
        bid_levels_.assign(count, FlatLevel{});
        ask_levels_.assign(count, FlatLevel{});
        best_bid_tick_ = -1;
        best_ask_tick_ = -1;
    }

    // set absolute level volume and order count
    void set_level(CompactSide side, int32_t price_tick, uint32_t qty, uint32_t order_count) {
        if (!is_valid_tick(price_tick)) return;
        size_t idx = tick_to_index(price_tick);
        auto& target = (side == CompactSide::Buy) ? bid_levels_ : ask_levels_;
        target[idx].quantity = qty;
        target[idx].order_count = order_count;

        if (qty > 0) {
            if (side == CompactSide::Buy) {
                if (best_bid_tick_ == -1 || price_tick > best_bid_tick_) {
                    best_bid_tick_ = price_tick;
                }
            } else {
                if (best_ask_tick_ == -1 || price_tick < best_ask_tick_) {
                    best_ask_tick_ = price_tick;
                }
            }
        } else {
            clear_level(side, price_tick);
        }
    }

    // apply incremental volume and order count delta
    void apply_delta(CompactSide side, int32_t price_tick, int32_t qty_delta, int32_t order_delta) {
        if (!is_valid_tick(price_tick)) return;
        size_t idx = tick_to_index(price_tick);
        auto& target = (side == CompactSide::Buy) ? bid_levels_ : ask_levels_;

        int64_t new_qty = static_cast<int64_t>(target[idx].quantity) + qty_delta;
        int64_t new_orders = static_cast<int64_t>(target[idx].order_count) + order_delta;

        target[idx].quantity = static_cast<uint32_t>(std::max<int64_t>(0, new_qty));
        target[idx].order_count = static_cast<uint32_t>(std::max<int64_t>(0, new_orders));

        if (target[idx].quantity == 0) {
            clear_level(side, price_tick);
        } else if (side == CompactSide::Buy && (best_bid_tick_ == -1 || price_tick > best_bid_tick_)) {
            best_bid_tick_ = price_tick;
        } else if (side == CompactSide::Sell && (best_ask_tick_ == -1 || price_tick < best_ask_tick_)) {
            best_ask_tick_ = price_tick;
        }
    }

    // clear level and scan for subsequent best bid/ask
    void clear_level(CompactSide side, int32_t price_tick) {
        if (!is_valid_tick(price_tick)) return;
        size_t idx = tick_to_index(price_tick);
        auto& target = (side == CompactSide::Buy) ? bid_levels_ : ask_levels_;
        target[idx] = FlatLevel{};

        if (side == CompactSide::Buy && price_tick == best_bid_tick_) {
            // scan downward for next best resting bid
            best_bid_tick_ = -1;
            for (int32_t t = price_tick - 1; t >= min_tick_; --t) {
                if (bid_levels_[tick_to_index(t)].quantity > 0) {
                    best_bid_tick_ = t;
                    break;
                }
            }
        } else if (side == CompactSide::Sell && price_tick == best_ask_tick_) {
            // scan upward for next best resting ask
            best_ask_tick_ = -1;
            for (int32_t t = price_tick + 1; t <= max_tick_; ++t) {
                if (ask_levels_[tick_to_index(t)].quantity > 0) {
                    best_ask_tick_ = t;
                    break;
                }
            }
        }
    }

    // retrieve resting volume at a specific tick
    [[nodiscard]] uint32_t volume_at_tick(CompactSide side, int32_t price_tick) const noexcept {
        if (!is_valid_tick(price_tick)) return 0;
        const auto& target = (side == CompactSide::Buy) ? bid_levels_ : ask_levels_;
        return target[tick_to_index(price_tick)].quantity;
    }

    // retrieve resting order count at a specific tick
    [[nodiscard]] uint32_t orders_at_tick(CompactSide side, int32_t price_tick) const noexcept {
        if (!is_valid_tick(price_tick)) return 0;
        const auto& target = (side == CompactSide::Buy) ? bid_levels_ : ask_levels_;
        return target[tick_to_index(price_tick)].order_count;
    }

    [[nodiscard]] int32_t best_bid_tick() const noexcept { return best_bid_tick_; }
    [[nodiscard]] int32_t best_ask_tick() const noexcept { return best_ask_tick_; }

    [[nodiscard]] int32_t spread_ticks() const noexcept {
        if (best_bid_tick_ != -1 && best_ask_tick_ != -1) {
            return best_ask_tick_ - best_bid_tick_;
        }
        return -1;
    }

    [[nodiscard]] double mid_tick() const noexcept {
        if (best_bid_tick_ != -1 && best_ask_tick_ != -1) {
            return (best_bid_tick_ + best_ask_tick_) * 0.5;
        }
        return -1.0;
    }

    void clear() noexcept {
        std::fill(bid_levels_.begin(), bid_levels_.end(), FlatLevel{});
        std::fill(ask_levels_.begin(), ask_levels_.end(), FlatLevel{});
        best_bid_tick_ = -1;
        best_ask_tick_ = -1;
    }

    [[nodiscard]] uint32_t best_bid_volume() const noexcept {
        return (best_bid_tick_ != -1) ? volume_at_tick(CompactSide::Buy, best_bid_tick_) : 0;
    }

    [[nodiscard]] uint32_t best_ask_volume() const noexcept {
        return (best_ask_tick_ != -1) ? volume_at_tick(CompactSide::Sell, best_ask_tick_) : 0;
    }

    [[nodiscard]] int32_t min_tick() const noexcept { return min_tick_; }
    [[nodiscard]] int32_t max_tick() const noexcept { return max_tick_; }
};

} // namespace curb
