#pragma once

#include <cmath>
#include <string>
#include <unordered_map>
#include <algorithm>
#include "curb/core/types.hpp"
#include "curb/feed/market_feed.hpp"
#include "curb/strategy/strategy.hpp"
#include "curb/strategy/context.hpp"

namespace curb {

// execution action chosen by expected value router
enum class ExecutionAction : uint8_t {
    Hold = 0,
    PassiveLimit = 1,
    AggressiveSweep = 2
};

// configurable parameters for parameterized native strategy
struct ParameterizedStrategyConfig {
    double shark_score_entry_long{0.65};
    double shark_score_entry_short{-0.65};
    double shark_score_exit_long{0.20};
    double shark_score_exit_short{-0.20};
    double min_cushion_ratio{1.5};
    double min_ofi{0.0};
    double take_profit_1{0.05};          // +5%
    double take_profit_2{0.10};         // +10%
    double stop_loss{0.03};             // -3%
    double breakeven_trigger{0.025};    // +2.5% MFE triggers ratchet
    double breakeven_offset{0.005};     // +0.5% locked stop
    Quantity fixed_order_quantity{1000};
    double max_position_pct{0.25};
    bool use_ev_router{true};
    bool allow_short{false};
    int max_holding_bars{90};
};

// native high-performance universal strategy with sharkscore, ev routing, and laddered exits
class ParameterizedStrategy : public IStrategy {
public:
    struct PositionTracker {
        bool in_position{false};
        bool is_short{false};
        Price entry_price{0.0};
        Quantity open_qty{0};
        Quantity original_qty{0};
        bool breakeven_active{false};
        Price effective_stop{0.0};
        bool tp1_executed{false};
        OrderId active_entry_order{0};
        OrderId active_exit_order{0};
        int holding_bars{0};
    };

private:
    ParameterizedStrategyConfig cfg_;
    std::unordered_map<std::string, PositionTracker> trackers_;
    std::unordered_map<std::string, double> rolling_ofi_;

public:
    explicit ParameterizedStrategy(ParameterizedStrategyConfig cfg = {})
        : cfg_(std::move(cfg)) {}

    [[nodiscard]] const ParameterizedStrategyConfig& config() const noexcept { return cfg_; }
    void set_config(const ParameterizedStrategyConfig& cfg) { cfg_ = cfg; }

    // continuous shark score synthesis in range [-1.0, 1.0]
    [[nodiscard]] double calculate_shark_score(uint32_t bid_vol,
                                               uint32_t ask_vol,
                                               double ofi,
                                               double broker_momentum) const noexcept {
        // normalized book imbalance cushion: (bid - ask) / (bid + ask)
        double total_vol = static_cast<double>(bid_vol + ask_vol);
        double cushion_norm = (total_vol > 0.0)
            ? (static_cast<double>(bid_vol) - static_cast<double>(ask_vol)) / total_vol
            : 0.0;

        // ofi compression via tanh
        double ofi_norm = std::tanh(ofi / 1000.0);

        // broker momentum clamped to [-1, 1]
        double broker_norm = std::clamp(broker_momentum, -1.0, 1.0);

        // weighted composite signal
        return 0.40 * cushion_norm + 0.30 * ofi_norm + 0.30 * broker_norm;
    }

    // closed-form expected value router comparing passive limit posting against aggressive sweeps
    [[nodiscard]] ExecutionAction evaluate_ev_routing(Side side,
                                                      Price best_bid,
                                                      Price best_ask,
                                                      double fill_prob,
                                                      double expected_alpha) const noexcept {
        if (!cfg_.use_ev_router) {
            return ExecutionAction::PassiveLimit;
        }

        Price mid = (best_bid + best_ask) * 0.5;
        if (mid <= 0.0) return ExecutionAction::Hold;

        double half_spread = (best_ask - best_bid) / (2.0 * mid);
        constexpr double maker_fee = 0.0015;
        constexpr double taker_fee = 0.0015;
        constexpr double adverse_selection_penalty = 0.0020;

        // ev_passive = P(fill) * (alpha - fee) - (1 - P(fill)) * adverse_penalty
        double ev_passive = fill_prob * (expected_alpha - maker_fee) - (1.0 - fill_prob) * adverse_selection_penalty;

        // ev_aggressive = 1.0 * (alpha - half_spread - fee)
        double ev_aggressive = 1.0 * (expected_alpha - half_spread - taker_fee);

        if (ev_passive <= 0.0 && ev_aggressive <= 0.0) {
            return ExecutionAction::Hold;
        }
        if (ev_aggressive > ev_passive) {
            return ExecutionAction::AggressiveSweep;
        }
        return ExecutionAction::PassiveLimit;
    }

    [[nodiscard]] bool is_breakeven_active(const std::string& symbol) const {
        auto it = trackers_.find(symbol);
        return (it != trackers_.end()) && it->second.breakeven_active;
    }

    [[nodiscard]] Price effective_stop_price(const std::string& symbol) const {
        auto it = trackers_.find(symbol);
        return (it != trackers_.end()) ? it->second.effective_stop : 0.0;
    }

    void on_init(StrategyContext& ctx) override {
        trackers_.clear();
        rolling_ofi_.clear();
        if (cfg_.allow_short) {
            ctx.set_allow_short(true);
        }
    }

    void on_quote(const MarketEvent& quote, StrategyContext& ctx) override {
        // track level updates for ofi and cushion calculations
    }

    void on_trade(const MarketEvent& trade, StrategyContext& ctx) override {
        // accumulate ofi signed volume
        double sign = (trade.side == Side::Buy) ? 1.0 : -1.0;
        rolling_ofi_[trade.symbol] += sign * static_cast<double>(trade.quantity);
    }

    void on_bar(const MarketEvent& bar, StrategyContext& ctx) override {
        auto& trk = trackers_[bar.symbol];
        Price current_price = (bar.close > 0.0) ? bar.close : bar.price;
        if (current_price <= 0.0) return;

        // evaluate position lifecycle
        if (trk.in_position) {
            trk.holding_bars++;
            double return_pct = 0.0;
            if (!trk.is_short) {
                return_pct = (current_price - trk.entry_price) / trk.entry_price;
            } else {
                return_pct = (trk.entry_price - current_price) / trk.entry_price;
            }

            // 1. check trailing breakeven trigger
            if (!trk.breakeven_active && return_pct >= cfg_.breakeven_trigger) {
                trk.breakeven_active = true;
                if (!trk.is_short) {
                    trk.effective_stop = trk.entry_price * (1.0 + cfg_.breakeven_offset);
                } else {
                    trk.effective_stop = trk.entry_price * (1.0 - cfg_.breakeven_offset);
                }
            }

            // 2. check stop-loss or active breakeven stop hit
            bool stop_hit = false;
            if (!trk.is_short) {
                if (current_price <= trk.effective_stop && trk.breakeven_active) stop_hit = true;
                if (return_pct <= -cfg_.stop_loss) stop_hit = true;
            } else {
                if (current_price >= trk.effective_stop && trk.breakeven_active) stop_hit = true;
                if (return_pct <= -cfg_.stop_loss) stop_hit = true;
            }

            if (stop_hit) {
                // emergency market exit
                if (!trk.is_short) {
                    ctx.sell_limit(bar.symbol, current_price, trk.open_qty);
                } else {
                    ctx.buy_limit(bar.symbol, current_price, trk.open_qty);
                }
                return;
            }

            // 3. check take-profit 2 (full remaining exit)
            if (return_pct >= cfg_.take_profit_2) {
                if (!trk.is_short) {
                    ctx.sell_limit(bar.symbol, current_price, trk.open_qty);
                } else {
                    ctx.buy_limit(bar.symbol, current_price, trk.open_qty);
                }
                return;
            }

            // 4. check take-profit 1 (50% scale-out)
            if (!trk.tp1_executed && return_pct >= cfg_.take_profit_1) {
                Quantity scale_qty = trk.original_qty / 2;
                if (scale_qty > 0 && scale_qty <= trk.open_qty) {
                    trk.tp1_executed = true;
                    if (!trk.is_short) {
                        ctx.sell_limit(bar.symbol, current_price, scale_qty);
                    } else {
                        ctx.buy_limit(bar.symbol, current_price, scale_qty);
                    }
                }
                return;
            }

            // 5. check holding bar timeout
            if (trk.holding_bars >= cfg_.max_holding_bars) {
                if (!trk.is_short) {
                    ctx.sell_limit(bar.symbol, current_price, trk.open_qty);
                } else {
                    ctx.buy_limit(bar.symbol, current_price, trk.open_qty);
                }
                return;
            }

            return; // already in position, do not evaluate new entries
        }

        // flat: evaluate entry signal
        double signal = 0.0;
        if (!bar.features.empty()) {
            signal = bar.features[0];
        } else {
            const auto* bk = ctx.find_book(bar.symbol);
            if (bk) {
                signal = calculate_shark_score(bk->best_bid_qty(), bk->best_ask_qty(),
                                              rolling_ofi_[bar.symbol], 0.0);
            }
        }

        // long entry
        if (signal >= cfg_.shark_score_entry_long) {
            Quantity qty = cfg_.fixed_order_quantity;
            Price order_px = current_price;
            const auto* bk = ctx.find_book(bar.symbol);
            if (bk && bk->best_bid() > 0.0) {
                order_px = bk->best_bid();
            }
            auto [oid, reason] = ctx.buy_limit(bar.symbol, order_px, qty);
            if (reason == RejectReason::None) {
                trk.active_entry_order = oid;
            }
        }
        // short entry
        else if (cfg_.allow_short && signal <= cfg_.shark_score_entry_short) {
            Quantity qty = cfg_.fixed_order_quantity;
            Price order_px = current_price;
            const auto* bk = ctx.find_book(bar.symbol);
            if (bk && bk->best_ask() > 0.0) {
                order_px = bk->best_ask();
            }
            auto [oid, reason] = ctx.sell_limit(bar.symbol, order_px, qty);
            if (reason == RejectReason::None) {
                trk.active_entry_order = oid;
            }
        }
    }

    void on_fill(const Fill& fill, StrategyContext& ctx) override {
        auto& trk = trackers_[fill.symbol];

        // check if this fill opens or increases a position
        if (!trk.in_position) {
            trk.in_position = true;
            trk.is_short = (fill.side == Side::Sell);
            trk.entry_price = fill.price;
            trk.open_qty = fill.quantity;
            trk.original_qty = fill.quantity;
            trk.breakeven_active = false;
            trk.tp1_executed = false;
            trk.holding_bars = 0;
            if (!trk.is_short) {
                trk.effective_stop = fill.price * (1.0 - cfg_.stop_loss);
            } else {
                trk.effective_stop = fill.price * (1.0 + cfg_.stop_loss);
            }
        } else {
            // position reduction / exit
            if ((!trk.is_short && fill.side == Side::Sell) || (trk.is_short && fill.side == Side::Buy)) {
                if (fill.quantity >= trk.open_qty) {
                    trk.open_qty = 0;
                    trk.in_position = false;
                    trk.breakeven_active = false;
                } else {
                    trk.open_qty -= fill.quantity;
                }
            }
        }
    }
};

} // namespace curb
