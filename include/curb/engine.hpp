#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>
#include "curb/analytics/metrics.hpp"
#include "curb/analytics/monte_carlo.hpp"
#include "curb/feed/data_sanitizer.hpp"
#include "curb/feed/market_feed.hpp"
#include "curb/strategy/context.hpp"
#include "curb/strategy/strategy.hpp"

namespace curb {

// complete output bundle produced by a backtest run
struct BacktestResult {
    std::vector<Timestamp> timestamps;
    std::vector<double> equity_curve;
    std::vector<double> balance_curve;
    std::vector<Fill> fills;
    std::vector<TradeRecord> trades;
    PerformanceMetrics metrics{};
    uint64_t events_processed{0};
    uint64_t events_dropped{0};

    MonteCarloResult run_monte_carlo(size_t num_paths = 10000,
                                     double ruin_threshold = 0.15,
                                     uint64_t seed = 42) const {
        return curb::run_monte_carlo(trades, metrics.initial_deposit, num_paths, ruin_threshold, seed);
    }
};

// top-level event-driven backtest orchestrator
class BacktestEngine {
private:
    struct OpenExcursionTracker {
        Side side{Side::Buy};
        Price entry_price{0.0};
        Quantity open_qty{0};
        Timestamp entry_time_ns{0};
        double max_favorable_pnl{0.0};
        double max_adverse_pnl{0.0};
    };

    StrategyContext ctx_;
    DataSanitizer* sanitizer_{nullptr};
    double periods_per_year_{252.0};
    double risk_free_rate_{0.0};

    static void update_excursion(OpenExcursionTracker& tr, Price mark_px, double multiplier) noexcept {
        if (tr.open_qty <= 0 || mark_px <= 0.0) return;
        double raw_diff = (tr.side == Side::Buy)
                              ? (mark_px - tr.entry_price)
                              : (tr.entry_price - mark_px);
        double open_pnl = raw_diff * static_cast<double>(tr.open_qty) * multiplier;
        if (open_pnl > tr.max_favorable_pnl) tr.max_favorable_pnl = open_pnl;
        if (open_pnl < tr.max_adverse_pnl) tr.max_adverse_pnl = open_pnl;
    }

public:
    explicit BacktestEngine(double initial_cash = 100'000'000.0,
                            int64_t gateway_latency_ns = 0)
        : ctx_(initial_cash, gateway_latency_ns) {}

    StrategyContext& context() noexcept { return ctx_; }
    const StrategyContext& context() const noexcept { return ctx_; }

    void set_fee_model(const IFeeModel* fee_model) noexcept { ctx_.set_fee_model(fee_model); }
    void set_tick_rule(const ITickRule* tick_rule) noexcept { ctx_.set_tick_rule(tick_rule); }
    void set_sanitizer(DataSanitizer* sanitizer) noexcept { sanitizer_ = sanitizer; }
    void set_periods_per_year(double ppy) noexcept { periods_per_year_ = ppy; }
    void set_risk_free_rate(double rfr) noexcept { risk_free_rate_ = rfr; }

    void register_instrument(const InstrumentSpec& spec) {
        ctx_.register_instrument(spec);
    }

    // executes a backtest over an in-memory span of market events
    BacktestResult run(std::span<const MarketEvent> events, IStrategy& strategy) {
        BacktestResult res{};
        double initial_cash = ctx_.portfolio().initial_cash();

        strategy.on_init(ctx_);

        size_t processed_fills = 0;
        std::unordered_map<std::string, OpenExcursionTracker> open_trackers;

        for (const auto& ev : events) {
            if (sanitizer_ && (!sanitizer_->is_valid_board(ev.market_board) || (ev.event_type == EventType::Trade && !sanitizer_->is_valid_trade(ev.timestamp_ns, ev.price, ev.quantity, ev.prev_close, ev.limits())))) {
                ++res.events_dropped;
                continue;
            }

            ctx_.step_event(ev, strategy);
            ++res.events_processed;

            // update excursion trackers on current mark price
            Price mark_px = (ev.event_type == EventType::Bar && ev.close > 0.0) ? ev.close : ev.price;
            auto tr_it = open_trackers.find(ev.symbol);
            if (tr_it != open_trackers.end() && mark_px > 0.0) {
                update_excursion(tr_it->second, mark_px, 1.0);
            }

            // inspect any newly generated fills to build round-trip trade records
            const auto& all_fills = ctx_.fill_history();
            while (processed_fills < all_fills.size()) {
                const Fill& f = all_fills[processed_fills++];
                res.fills.push_back(f);

                auto& tr = open_trackers[f.symbol];
                if (tr.open_qty == 0) {
                    tr.side = f.side;
                    tr.entry_price = f.price;
                    tr.open_qty = f.quantity;
                    tr.entry_time_ns = f.timestamp_ns;
                    tr.max_favorable_pnl = 0.0;
                    tr.max_adverse_pnl = 0.0;
                } else if (tr.side == f.side) {
                    double old_q = static_cast<double>(tr.open_qty);
                    double add_q = static_cast<double>(f.quantity);
                    tr.entry_price = (tr.entry_price * old_q + f.price * add_q) / (old_q + add_q);
                    tr.open_qty += f.quantity;
                } else {
                    Quantity closed = std::min<Quantity>(tr.open_qty, f.quantity);
                    update_excursion(tr, f.price, 1.0);
                    double gross_pnl = ((tr.side == Side::Buy)
                                            ? (f.price - tr.entry_price)
                                            : (tr.entry_price - f.price)) *
                                       static_cast<double>(closed);
                    double hold_sec = (f.timestamp_ns > tr.entry_time_ns)
                                          ? (static_cast<double>(f.timestamp_ns - tr.entry_time_ns) / 1e9)
                                          : 0.0;

                    res.trades.push_back(TradeRecord{
                        f.symbol,
                        tr.side,
                        tr.entry_price,
                        f.price,
                        static_cast<double>(closed),
                        gross_pnl,
                        tr.max_favorable_pnl,
                        tr.max_adverse_pnl,
                        hold_sec,
                        ExitReason::Signal
                    });

                    tr.open_qty -= closed;
                    if (tr.open_qty == 0) {
                        open_trackers.erase(f.symbol);
                    }
                }
            }

            // record equity and balance snapshot on bars and trades
            if (ev.event_type == EventType::Bar || ev.event_type == EventType::Trade) {
                res.timestamps.push_back(ev.timestamp_ns);
                res.equity_curve.push_back(ctx_.total_equity());
                res.balance_curve.push_back(ctx_.cash());
            }
        }

        strategy.on_finish(ctx_);

        res.metrics = calculate_performance_metrics(
            res.equity_curve,
            res.trades,
            initial_cash,
            periods_per_year_,
            risk_free_rate_,
            res.balance_curve);

        return res;
    }

    // executes a backtest over any streaming IMarketFeed
    BacktestResult run(IMarketFeed& feed, IStrategy& strategy) {
        std::vector<MarketEvent> events;
        MarketEvent ev;
        while (feed.next_event(ev)) {
            events.push_back(std::move(ev));
        }
        return run(events, strategy);
    }
};

} // namespace curb