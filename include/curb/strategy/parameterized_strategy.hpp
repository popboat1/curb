#pragma once

#include <algorithm>
#include <cmath>
#include <string>
#include <unordered_map>
#include "curb/core/types.hpp"
#include "curb/feed/market_feed.hpp"
#include "curb/strategy/context.hpp"
#include "curb/strategy/strategy.hpp"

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
    double take_profit_1{0.05};       // +5%
    double take_profit_2{0.10};       // +10%
    double stop_loss{0.03};           // -3%
    double breakeven_trigger{0.025};  // +2.5% mfe triggers ratchet
    double breakeven_offset{0.005};   // +0.5% locked stop
    Quantity fixed_order_quantity{1000};
    double max_position_pct{0.25};
    bool use_ev_router{true};
    bool allow_short{false};
    int max_holding_bars{90};
};

// native universal strategy with sharkscore, ev routing, and laddered exits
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
        Quantity active_exit_remaining{0};
        int holding_bars{0};
    };

private:
    ParameterizedStrategyConfig cfg_;
    std::unordered_map<std::string, PositionTracker> trackers_;
    std::unordered_map<std::string, double> rolling_ofi_;

    static Price snap_order_price(Price price, Side side, const ITickRule* tick_rule) noexcept {
        if (price <= 0.0 || !tick_rule) return price;
        RoundMode mode = (side == Side::Buy) ? RoundMode::Floor : RoundMode::Ceil;
        Price snapped = tick_rule->snap(price, mode);
        if (snapped <= 0.0) snapped = tick_rule->snap(price, RoundMode::Nearest);
        return (snapped > 0.0) ? snapped : price;
    }

    void submit_exit(const std::string& symbol,
                     PositionTracker& trk,
                     Side exit_side,
                     Price raw_price,
                     Quantity qty,
                     StrategyContext& ctx) {
        if (qty <= 0 || trk.active_exit_order != 0) return;
        Price px = snap_order_price(raw_price, exit_side, ctx.tick_rule());
        auto [oid, reason] = (exit_side == Side::Buy)
            ? ctx.buy_limit(symbol, px, qty)
            : ctx.sell_limit(symbol, px, qty);
        if (reason == RejectReason::None) {
            trk.active_exit_order = oid;
            trk.active_exit_remaining = qty;
        }
    }

public:
    explicit ParameterizedStrategy(ParameterizedStrategyConfig cfg = {})
        : cfg_(std::move(cfg)) {}

    [[nodiscard]] const ParameterizedStrategyConfig& config() const noexcept { return cfg_; }
    void set_config(const ParameterizedStrategyConfig& cfg) { cfg_ = cfg; }

    // stateless scoring helper shared between legacy StrategyContext and TensorEngine
    [[nodiscard]] static double compute_shark_score(uint32_t bid_vol,
                                                    uint32_t ask_vol,
                                                    double ofi,
                                                    double broker_momentum) noexcept {
        double total_vol = static_cast<double>(bid_vol) + static_cast<double>(ask_vol);
        double cushion_norm = (total_vol > 0.0)
            ? (static_cast<double>(bid_vol) - static_cast<double>(ask_vol)) / total_vol
            : 0.0;
        double ofi_norm = std::tanh(ofi / 1000.0);
        double broker_norm = std::clamp(broker_momentum, -1.0, 1.0);
        return 0.40 * cushion_norm + 0.30 * ofi_norm + 0.30 * broker_norm;
    }

    // stateless expected-value router shared between legacy StrategyContext and TensorEngine
    [[nodiscard]] static ExecutionAction route_expected_value(Side /*side*/,
                                                              Price best_bid,
                                                              Price best_ask,
                                                              double fill_prob,
                                                              double expected_alpha,
                                                              bool use_ev_router = true,
                                                              double maker_fee = 0.0015,
                                                              double taker_fee = 0.0015,
                                                              double adverse_selection_penalty = 0.0020) noexcept {
        if (!use_ev_router) {
            return ExecutionAction::PassiveLimit;
        }
        if (!std::isfinite(best_bid) || !std::isfinite(best_ask) ||
            best_bid <= 0.0 || best_ask <= 0.0 || best_ask < best_bid ||
            !std::isfinite(expected_alpha)) {
            return ExecutionAction::Hold;
        }

        Price mid = (best_bid + best_ask) * 0.5;
        if (mid <= 0.0) return ExecutionAction::Hold;

        double p_fill = std::isfinite(fill_prob) ? std::clamp(fill_prob, 0.0, 1.0) : 0.0;
        double half_spread = (best_ask - best_bid) / (2.0 * mid);

        double ev_passive = p_fill * (expected_alpha - maker_fee) - (1.0 - p_fill) * adverse_selection_penalty;
        double ev_aggressive = expected_alpha - half_spread - taker_fee;

        if (ev_passive <= 0.0 && ev_aggressive <= 0.0) {
            return ExecutionAction::Hold;
        }
        if (ev_aggressive > ev_passive) {
            return ExecutionAction::AggressiveSweep;
        }
        return ExecutionAction::PassiveLimit;
    }

    // continuous shark score synthesis in range [-1.0, 1.0]
    [[nodiscard]] double calculate_shark_score(uint32_t bid_vol,
                                               uint32_t ask_vol,
                                               double ofi,
                                               double broker_momentum) const noexcept {
        return compute_shark_score(bid_vol, ask_vol, ofi, broker_momentum);
    }

    // closed-form expected value router comparing passive limit posting against aggressive sweeps
    [[nodiscard]] ExecutionAction evaluate_ev_routing(Side side,
                                                      Price best_bid,
                                                      Price best_ask,
                                                      double fill_prob,
                                                      double expected_alpha) const noexcept {
        return route_expected_value(side, best_bid, best_ask, fill_prob, expected_alpha, cfg_.use_ev_router);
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

    void on_quote(const MarketEvent& /*quote*/, StrategyContext& /*ctx*/) override {}

    void on_trade(const MarketEvent& trade, StrategyContext& /*ctx*/) override {
        double sign = (trade.side == Side::Buy) ? 1.0 : -1.0;
        rolling_ofi_[trade.symbol] += sign * static_cast<double>(trade.quantity);
    }

    void on_bar(const MarketEvent& bar, StrategyContext& ctx) override {
        auto& trk = trackers_[bar.symbol];
        Price current_price = (bar.close > 0.0) ? bar.close : bar.price;
        if (current_price <= 0.0) return;

        if (trk.in_position) {
            trk.holding_bars++;
            double return_pct = !trk.is_short
                ? (current_price - trk.entry_price) / trk.entry_price
                : (trk.entry_price - current_price) / trk.entry_price;

            if (!trk.breakeven_active && return_pct >= cfg_.breakeven_trigger) {
                trk.breakeven_active = true;
                trk.effective_stop = !trk.is_short
                    ? trk.entry_price * (1.0 + cfg_.breakeven_offset)
                    : trk.entry_price * (1.0 - cfg_.breakeven_offset);
            }

            if (trk.active_exit_order != 0) {
                return;
            }

            Side exit_side = trk.is_short ? Side::Buy : Side::Sell;
            bool stop_hit = (return_pct <= -cfg_.stop_loss) ||
                (trk.breakeven_active && (!trk.is_short ? (current_price <= trk.effective_stop)
                                                        : (current_price >= trk.effective_stop)));
            if (stop_hit) {
                submit_exit(bar.symbol, trk, exit_side, current_price, trk.open_qty, ctx);
                return;
            }

            if (return_pct >= cfg_.take_profit_2) {
                submit_exit(bar.symbol, trk, exit_side, current_price, trk.open_qty, ctx);
                return;
            }

            if (!trk.tp1_executed && return_pct >= cfg_.take_profit_1) {
                Quantity lot = std::max<Quantity>(1, ctx.portfolio().get_spec(bar.symbol).lot_size);
                Quantity scale_qty = ((trk.original_qty / 2) / lot) * lot;
                if (scale_qty > 0 && scale_qty <= trk.open_qty) {
                    trk.tp1_executed = true;
                    submit_exit(bar.symbol, trk, exit_side, current_price, scale_qty, ctx);
                }
                return;
            }

            if (trk.holding_bars >= cfg_.max_holding_bars) {
                submit_exit(bar.symbol, trk, exit_side, current_price, trk.open_qty, ctx);
                return;
            }
            return;
        }

        if (trk.active_entry_order != 0) {
            return;
        }

        double signal = 0.0;
        const auto* bk = ctx.find_book(bar.symbol);
        if (!bar.features.empty()) {
            signal = bar.features[0];
        } else if (bk) {
            signal = calculate_shark_score(
                static_cast<uint32_t>(bk->best_bid_qty()),
                static_cast<uint32_t>(bk->best_ask_qty()),
                rolling_ofi_[bar.symbol],
                0.0);
        }

        Side entry_side = Side::Buy;
        bool want_entry = false;
        if (signal >= cfg_.shark_score_entry_long) {
            entry_side = Side::Buy;
            want_entry = true;
        } else if (cfg_.allow_short && signal <= cfg_.shark_score_entry_short) {
            entry_side = Side::Sell;
            want_entry = true;
        }
        if (!want_entry) return;

        Quantity qty = cfg_.fixed_order_quantity;
        Price bb = (bk && bk->best_bid() > 0.0) ? bk->best_bid() : current_price;
        Price ba = (bk && bk->best_ask() > 0.0) ? bk->best_ask() : current_price;
        Price order_px = (entry_side == Side::Buy) ? bb : ba;

        if (cfg_.use_ev_router && bk && bk->best_bid() > 0.0 && bk->best_ask() >= bk->best_bid()) {
            Quantity bar_vol = (bar.volume > 0) ? bar.volume : bar.quantity;
            Quantity q_ahead = (entry_side == Side::Buy) ? bk->best_bid_qty() : bk->best_ask_qty();
            double denom = static_cast<double>(q_ahead + qty);
            double fill_prob = (bar_vol > 0 && denom > 0.0)
                ? std::clamp(static_cast<double>(bar_vol) / denom, 0.05, 0.95)
                : 0.85;
            double expected_alpha = (bar.features.size() > 1) ? bar.features[1] : (std::abs(signal) * 0.01);

            ExecutionAction act = evaluate_ev_routing(entry_side, bk->best_bid(), bk->best_ask(), fill_prob, expected_alpha);
            if (act == ExecutionAction::Hold) return;
            if (act == ExecutionAction::AggressiveSweep) {
                order_px = (entry_side == Side::Buy) ? bk->best_ask() : bk->best_bid();
            } else {
                order_px = (entry_side == Side::Buy) ? bk->best_bid() : bk->best_ask();
            }
        }

        order_px = snap_order_price(order_px, entry_side, ctx.tick_rule());
        auto [oid, reason] = (entry_side == Side::Buy)
            ? ctx.buy_limit(bar.symbol, order_px, qty)
            : ctx.sell_limit(bar.symbol, order_px, qty);
        if (reason == RejectReason::None) {
            trk.active_entry_order = oid;
        }
    }

    void on_reject(OrderId order_id, RejectReason /*reason*/, StrategyContext& /*ctx*/) override {
        for (auto& [_, trk] : trackers_) {
            if (trk.active_entry_order == order_id) {
                trk.active_entry_order = 0;
            }
            if (trk.active_exit_order == order_id) {
                trk.active_exit_order = 0;
                trk.active_exit_remaining = 0;
            }
        }
    }

    void on_fill(const Fill& fill, StrategyContext& /*ctx*/) override {
        auto& trk = trackers_[fill.symbol];
        if (fill.order_id != 0 && fill.order_id == trk.active_entry_order) {
            trk.active_entry_order = 0;
        }
        if (fill.order_id != 0 && fill.order_id == trk.active_exit_order) {
            trk.active_exit_remaining = (fill.quantity >= trk.active_exit_remaining)
                ? 0
                : (trk.active_exit_remaining - fill.quantity);
            if (trk.active_exit_remaining == 0) {
                trk.active_exit_order = 0;
            }
        }

        if (!trk.in_position) {
            trk.in_position = true;
            trk.is_short = (fill.side == Side::Sell);
            trk.entry_price = fill.price;
            trk.open_qty = fill.quantity;
            trk.original_qty = fill.quantity;
            trk.breakeven_active = false;
            trk.tp1_executed = false;
            trk.holding_bars = 0;
            trk.effective_stop = !trk.is_short
                ? fill.price * (1.0 - cfg_.stop_loss)
                : fill.price * (1.0 + cfg_.stop_loss);
        } else if (trk.is_short == (fill.side == Side::Sell)) {
            double old_q = static_cast<double>(trk.open_qty);
            double add_q = static_cast<double>(fill.quantity);
            trk.entry_price = (trk.entry_price * old_q + fill.price * add_q) / (old_q + add_q);
            trk.open_qty += fill.quantity;
            trk.original_qty += fill.quantity;
        } else {
            if (fill.quantity >= trk.open_qty) {
                Quantity flip_rem = fill.quantity - trk.open_qty;
                if (flip_rem > 0) {
                    trk.is_short = (fill.side == Side::Sell);
                    trk.entry_price = fill.price;
                    trk.open_qty = flip_rem;
                    trk.original_qty = flip_rem;
                    trk.breakeven_active = false;
                    trk.tp1_executed = false;
                    trk.holding_bars = 0;
                    trk.effective_stop = !trk.is_short
                        ? fill.price * (1.0 - cfg_.stop_loss)
                        : fill.price * (1.0 + cfg_.stop_loss);
                } else {
                    trk.open_qty = 0;
                    trk.in_position = false;
                    trk.breakeven_active = false;
                    trk.active_exit_order = 0;
                    trk.active_exit_remaining = 0;
                }
            } else {
                trk.open_qty -= fill.quantity;
            }
        }
    }
};

} // namespace curb
