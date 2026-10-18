#pragma once

#include <string>
#include <string_view>
#include "curb/core/types.hpp"
#include "curb/core/fraksi.hpp"

namespace curb {

struct SanitizeConfig {
    bool filter_non_regular_board{true}; // only allows "RG" board
    bool reject_crossed_books{true};     // drops quotes where bid >= ask
    bool enforce_statutory_bounds{true}; // drops prices outside daily ARA/ARB
    bool drop_zero_volume_trades{true};  // drops phantom 0-volume trades
    bool enforce_monotonic_time{true};   // drops packets going backward in time
    double max_tick_jump_pct{0.025};     // drops intraday single-print off-market jumps > 2.5%
    double max_overnight_gap_pct{0.15};  // drops overnight opening spikes > 15%
};

class DataSanitizer {
private:
    SanitizeConfig config_;
    int64_t last_timestamp_ns_{0};
    Price last_valid_price_{0.0};
    uint64_t dropped_count_{0};

public:
    explicit DataSanitizer(SanitizeConfig config = {}) : config_(config) {}

    uint64_t dropped_count() const noexcept { return dropped_count_; }

    void reset() noexcept {
        last_timestamp_ns_ = 0;
        last_valid_price_ = 0.0;
        dropped_count_ = 0;
    }

    // validates market board (idx: "RG" regular, "NG" negotiated, "TN" tunai)
    bool is_valid_board(std::string_view board) {
        if (config_.filter_non_regular_board && board != "RG" && board != "BOARD_TYPE_REGULAR" && !board.empty()) {
            ++dropped_count_;
            return false;
        }
        return true;
    }

    // validates order book top-of-book sanity and optional monotonic timestamp
    bool is_valid_quote(Price best_bid, Price best_ask, int64_t timestamp_ns = 0) {
        if (config_.enforce_monotonic_time && timestamp_ns > 0) {
            if (timestamp_ns < last_timestamp_ns_) {
                ++dropped_count_;
                return false;
            }
        }
        if (config_.reject_crossed_books && best_bid > 0.0 && best_ask > 0.0) {
            if (to_key(best_bid) >= to_key(best_ask)) {
                ++dropped_count_;
                return false; // crossed or locked book
            }
        }
        if (timestamp_ns > 0) {
            last_timestamp_ns_ = timestamp_ns;
        }
        return true;
    }

    // validates trade execution prints
    bool is_valid_trade(int64_t timestamp_ns, Price price, Quantity quantity, 
                        Price prev_close = 0.0,
                        const InstrumentLimits& limits = {},
                        const ITickRule* tick_rule = nullptr) {
        if (config_.enforce_monotonic_time && timestamp_ns < last_timestamp_ns_) {
            ++dropped_count_;
            return false;
        }

        if (config_.drop_zero_volume_trades && quantity <= 0) {
            ++dropped_count_;
            return false;
        }

        // if official limits provided, use exact bounds; otherwise fallback to prev_close
        if (config_.enforce_statutory_bounds) {
            if (limits.is_valid()) {
                if (!limits.is_within_bounds(price)) {
                    ++dropped_count_;
                    return false;
                }
            } else if (prev_close > 0.0 && price > 0.0) {
                double max_move = (prev_close <= 200.0) ? 0.35 : (prev_close <= 5000.0 ? 0.25 : 0.20);
                double ara = prev_close * (1.0 + max_move);
                double arb = prev_close * (1.0 - max_move);

                if (price > ara * 1.01 || price < arb * 0.99) {
                    ++dropped_count_;
                    return false;
                }
            }
        }

        if (tick_rule && price > 0.0 && !tick_rule->is_valid(price)) {
            ++dropped_count_;
            return false;
        }
        if (config_.max_tick_jump_pct > 0.0 && last_valid_price_ > 0.0 && price > 0.0) {
            bool is_overnight = (timestamp_ns - last_timestamp_ns_) > 3600LL * 1000000000LL;
            double max_jump = is_overnight ? config_.max_overnight_gap_pct : config_.max_tick_jump_pct;
            if (std::abs(price - last_valid_price_) / last_valid_price_ > max_jump) {
                ++dropped_count_;
                return false;
            }
        }
        if (price > 0.0) {
            last_valid_price_ = price;
        }
        last_timestamp_ns_ = timestamp_ns;
        return true;
    }
};

} // namespace curb