#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include "curb/core/fraksi.hpp"
#include "curb/core/types.hpp"

namespace curb {

enum class IdxArbRegime : uint8_t {
    AutoByDate = 0,       // switches to Asymmetric7_Oct2026 inside [2026-10-20, 2026-12-31] WIB, else Asymmetric15
    Asymmetric7_Oct2026 = 1, // IDX SK Direksi No. Kep-00158/BEI/10-2026
    Asymmetric15 = 2,     // standard 2025-2026 asymmetric 15% ARB across tiers
    SymmetricLegacy = 3   // pre-2025 symmetric 35/25/20% bounds
};

struct SanitizeConfig {
    bool filter_non_regular_board{true}; // only allows "RG" board
    bool reject_crossed_books{true};     // drops quotes where bid >= ask
    bool enforce_statutory_bounds{true}; // drops prices outside daily ARA/ARB
    bool drop_zero_volume_trades{true};  // drops phantom 0-volume trades
    bool enforce_monotonic_time{true};   // drops packets going backward in time
    double max_tick_jump_pct{0.025};     // drops intraday single-print off-market jumps > 2.5%
    double max_overnight_gap_pct{0.15};  // drops overnight opening spikes > 15%
    IdxArbRegime arb_regime{IdxArbRegime::AutoByDate};
};

class DataSanitizer {
public:
    // 2026-10-20 00:00:00 WIB == 2026-10-19 17:00:00 UTC
    static constexpr int64_t kOct2026Arb7StartNs = 1'792'429'200'000'000'000LL;
    // 2027-01-01 00:00:00 WIB == 2026-12-31 17:00:00 UTC (exclusive end of 2026-12-31 WIB)
    static constexpr int64_t kOct2026Arb7EndExclusiveNs = 1'798'736'400'000'000'000LL;

private:
    struct SymbolState {
        int64_t last_timestamp_ns{0};
        Price last_valid_price{0.0};
    };

    struct TransparentStringHash {
        using is_transparent = void;
        size_t operator()(std::string_view sv) const noexcept {
            return std::hash<std::string_view>{}(sv);
        }
        size_t operator()(const std::string& s) const noexcept {
            return std::hash<std::string_view>{}(s);
        }
    };

    SanitizeConfig config_;
    std::unordered_map<std::string, SymbolState, TransparentStringHash, std::equal_to<>> symbol_states_;
    uint64_t dropped_count_{0};

    SymbolState& state_for(std::string_view symbol) {
        auto it = symbol_states_.find(symbol);
        if (it != symbol_states_.end()) {
            return it->second;
        }
        return symbol_states_.emplace(std::string(symbol), SymbolState{}).first->second;
    }

public:
    explicit DataSanitizer(SanitizeConfig config = {}) : config_(config) {}

    [[nodiscard]] const SanitizeConfig& config() const noexcept { return config_; }
    uint64_t dropped_count() const noexcept { return dropped_count_; }

    void reset() noexcept {
        symbol_states_.clear();
        dropped_count_ = 0;
    }

    static constexpr IdxArbRegime resolve_regime(IdxArbRegime configured, int64_t timestamp_ns) noexcept {
        if (configured != IdxArbRegime::AutoByDate) {
            return configured;
        }
        if (timestamp_ns >= kOct2026Arb7StartNs && timestamp_ns < kOct2026Arb7EndExclusiveNs) {
            return IdxArbRegime::Asymmetric7_Oct2026;
        }
        return IdxArbRegime::Asymmetric15;
    }

    static InstrumentLimits compute_fallback_limits(Price prev_close,
                                                    IdxArbRegime configured,
                                                    int64_t timestamp_ns = 0) noexcept {
        InstrumentLimits out{0.0, 0.0, prev_close};
        if (prev_close <= 0.0) return out;

        IdxArbRegime regime = resolve_regime(configured, timestamp_ns);
        if (regime == IdxArbRegime::Asymmetric7_Oct2026) {
            if (prev_close <= 10.0) {
                out.ara_price = prev_close + 1.0;
                out.arb_price = std::max(1.0, prev_close - 1.0);
            } else if (prev_close <= 14.0) {
                out.ara_price = prev_close * 1.35;
                out.arb_price = std::max(1.0, prev_close - 1.0);
            } else if (prev_close <= 200.0) {
                out.ara_price = prev_close * 1.35;
                out.arb_price = prev_close * 0.93;
            } else if (prev_close <= 5000.0) {
                out.ara_price = prev_close * 1.25;
                out.arb_price = prev_close * 0.93;
            } else {
                out.ara_price = prev_close * 1.20;
                out.arb_price = prev_close * 0.93;
            }
            return out;
        }

        double max_up = (prev_close <= 200.0) ? 0.35 : (prev_close <= 5000.0 ? 0.25 : 0.20);
        double max_down = (regime == IdxArbRegime::SymmetricLegacy) ? max_up : 0.15;
        out.ara_price = prev_close * (1.0 + max_up);
        out.arb_price = prev_close * (1.0 - max_down);
        return out;
    }

    // validates market board (idx: "RG" regular, "NG" negotiated, "TN" tunai)
    bool is_valid_board(std::string_view board) {
        if (config_.filter_non_regular_board && board != "RG" && board != "BOARD_TYPE_REGULAR" && !board.empty()) {
            ++dropped_count_;
            return false;
        }
        return true;
    }

    // validates order book top-of-book sanity and per-symbol monotonic timestamp
    bool is_valid_quote(Price best_bid,
                        Price best_ask,
                        int64_t timestamp_ns = 0,
                        std::string_view symbol = "") {
        SymbolState& st = state_for(symbol);
        if (config_.enforce_monotonic_time && timestamp_ns > 0) {
            if (timestamp_ns < st.last_timestamp_ns) {
                ++dropped_count_;
                return false;
            }
        }
        if (config_.reject_crossed_books && best_bid > 0.0 && best_ask > 0.0) {
            if (to_key(best_bid) >= to_key(best_ask)) {
                ++dropped_count_;
                return false;
            }
        }
        if (timestamp_ns > 0) {
            st.last_timestamp_ns = timestamp_ns;
        }
        return true;
    }

    // validates trade execution prints using per-symbol timestamp and jump state
    bool is_valid_trade(int64_t timestamp_ns,
                        Price price,
                        Quantity quantity,
                        Price prev_close = 0.0,
                        const InstrumentLimits& limits = {},
                        const ITickRule* tick_rule = nullptr,
                        std::string_view symbol = "") {
        SymbolState& st = state_for(symbol);

        if (config_.enforce_monotonic_time && timestamp_ns < st.last_timestamp_ns) {
            ++dropped_count_;
            return false;
        }

        if (config_.drop_zero_volume_trades && quantity <= 0) {
            ++dropped_count_;
            return false;
        }

        if (config_.enforce_statutory_bounds && price > 0.0) {
            if (limits.is_valid()) {
                if (!limits.is_within_bounds(price)) {
                    ++dropped_count_;
                    return false;
                }
            } else if (prev_close > 0.0) {
                InstrumentLimits fallback = compute_fallback_limits(prev_close, config_.arb_regime, timestamp_ns);
                if (!fallback.is_within_bounds(price)) {
                    ++dropped_count_;
                    return false;
                }
            }
        }

        if (tick_rule && price > 0.0 && !tick_rule->is_valid(price)) {
            ++dropped_count_;
            return false;
        }

        if (config_.max_tick_jump_pct > 0.0 && st.last_valid_price > 0.0 && price > 0.0) {
            bool is_overnight = (timestamp_ns - st.last_timestamp_ns) > 3600LL * 1000000000LL;
            double max_jump = is_overnight ? config_.max_overnight_gap_pct : config_.max_tick_jump_pct;
            if (std::abs(price - st.last_valid_price) / st.last_valid_price > max_jump) {
                ++dropped_count_;
                return false;
            }
        }

        if (price > 0.0) {
            st.last_valid_price = price;
        }
        st.last_timestamp_ns = timestamp_ns;
        return true;
    }
};

} // namespace curb
