#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/trampoline.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/optional.h>

#include "curb/core/types.hpp"
#include "curb/core/fraksi.hpp"
#include "curb/core/orderbook.hpp"
#include "curb/core/position.hpp"
#include "curb/fee/fee_model.hpp"
#include "curb/feed/data_sanitizer.hpp"
#include "curb/feed/market_feed.hpp"
#include "curb/analytics/metrics.hpp"
#include "curb/analytics/monte_carlo.hpp"
#include "curb/strategy/strategy.hpp"
#include "curb/strategy/context.hpp"
#include "curb/engine.hpp"

namespace nb = nanobind;
using namespace nb::literals;
using namespace curb;

// trampoline allowing python classes to inherit from curb.IStrategy
#define CURB_OVERRIDE_CTX(func) \
    nanobind::detail::ticket nb_ticket(nb_trampoline, #func, false); \
    if (nb_ticket.key.is_valid()) { \
        nb_trampoline.base().attr(nb_ticket.key)(nb::cast(&ctx, nb::rv_policy::reference)); \
    } else { \
        IStrategy::func(ctx); \
    }

#define CURB_OVERRIDE_EVENT_CTX(func, ev) \
    nanobind::detail::ticket nb_ticket(nb_trampoline, #func, false); \
    if (nb_ticket.key.is_valid()) { \
        nb_trampoline.base().attr(nb_ticket.key)( \
            nb::cast(&ev, nb::rv_policy::reference), \
            nb::cast(&ctx, nb::rv_policy::reference)); \
    } else { \
        IStrategy::func(ev, ctx); \
    }

class PyStrategy : public IStrategy {
public:
    NB_TRAMPOLINE(IStrategy, 8);

    void on_init(StrategyContext& ctx) override { CURB_OVERRIDE_CTX(on_init) }
    void on_bar(const MarketEvent& bar, StrategyContext& ctx) override { CURB_OVERRIDE_EVENT_CTX(on_bar, bar) }
    void on_quote(const MarketEvent& quote, StrategyContext& ctx) override { CURB_OVERRIDE_EVENT_CTX(on_quote, quote) }
    void on_trade(const MarketEvent& trade, StrategyContext& ctx) override { CURB_OVERRIDE_EVENT_CTX(on_trade, trade) }
    void on_mbo(const MarketEvent& mbo, StrategyContext& ctx) override { CURB_OVERRIDE_EVENT_CTX(on_mbo, mbo) }
    void on_fill(const Fill& fill, StrategyContext& ctx) override { CURB_OVERRIDE_EVENT_CTX(on_fill, fill) }
    void on_inference_ready(const InferenceResult& result, StrategyContext& ctx) override { CURB_OVERRIDE_EVENT_CTX(on_inference_ready, result) }
    void on_finish(StrategyContext& ctx) override { CURB_OVERRIDE_CTX(on_finish) }
};

NB_MODULE(curb_py, m) {
    m.doc() = "curb: high-performance c++20 universal backtesting engine";

    nb::enum_<Side>(m, "Side")
        .value("Buy", Side::Buy)
        .value("Sell", Side::Sell);

    nb::enum_<OrderType>(m, "OrderType")
        .value("Limit", OrderType::Limit)
        .value("Market", OrderType::Market);

    nb::enum_<TimeInForce>(m, "TimeInForce")
        .value("GTC", TimeInForce::GTC)
        .value("IOC", TimeInForce::IOC)
        .value("Day", TimeInForce::Day);

    nb::enum_<SweepPolicy>(m, "SweepPolicy")
        .value("Optimistic", SweepPolicy::Optimistic)
        .value("CappedByTradeVolume", SweepPolicy::CappedByTradeVolume);

    nb::enum_<RejectReason>(m, "RejectReason")
        .value("None", RejectReason::None)
        .value("InvalidPriceOrQty", RejectReason::InvalidPriceOrQty)
        .value("PriceOutOfLimits", RejectReason::PriceOutOfLimits)
        .value("InvalidTick", RejectReason::InvalidTick)
        .value("InvalidLot", RejectReason::InvalidLot)
        .value("DuplicateOrderId", RejectReason::DuplicateOrderId)
        .value("UnknownOrder", RejectReason::UnknownOrder)
        .value("SessionClosed", RejectReason::SessionClosed)
        .value("InsufficientCash", RejectReason::InsufficientCash);
    m.attr("RejectReason").attr("Ok") = m.attr("RejectReason").attr("None");

    nb::enum_<EventType>(m, "EventType")
        .value("Bar", EventType::Bar)
        .value("Quote", EventType::Quote)
        .value("Trade", EventType::Trade)
        .value("Mbo", EventType::Mbo)
        .value("AltData", EventType::AltData);

    nb::enum_<ExitReason>(m, "ExitReason")
        .value("Signal", ExitReason::Signal)
        .value("TakeProfit", ExitReason::TakeProfit)
        .value("StopLoss", ExitReason::StopLoss)
        .value("TrailingStop", ExitReason::TrailingStop)
        .value("TimeExpired", ExitReason::TimeExpired);

    nb::class_<InstrumentLimits>(m, "InstrumentLimits")
        .def(nb::init<Price, Price, Price>(),
             "ara_price"_a = 0.0, "arb_price"_a = 0.0, "prev_close"_a = 0.0)
        .def_rw("ara_price", &InstrumentLimits::ara_price)
        .def_rw("arb_price", &InstrumentLimits::arb_price)
        .def_rw("prev_close", &InstrumentLimits::prev_close);

    nb::class_<InstrumentSpec>(m, "InstrumentSpec")
        .def(nb::init<>())
        .def_rw("symbol_id", &InstrumentSpec::symbol_id)
        .def_rw("symbol", &InstrumentSpec::symbol)
        .def_rw("multiplier", &InstrumentSpec::multiplier)
        .def_rw("lot_size", &InstrumentSpec::lot_size)
        .def_rw("qty_precision", &InstrumentSpec::qty_precision)
        .def_rw("limits", &InstrumentSpec::limits)
        .def_static("idx_equity", &InstrumentSpec::idx_equity,
                    "symbol"_a, "prev_close"_a = 0.0, "ara"_a = 0.0, "arb"_a = 0.0, "id"_a = 0);

    nb::class_<ITickRule>(m, "ITickRule");
    nb::class_<IdxFraksi, ITickRule>(m, "IdxFraksi")
        .def(nb::init<>())
        .def("tick_size", &IdxFraksi::tick_size)
        .def("is_valid", &IdxFraksi::is_valid)
        .def("round_down", [](const IdxFraksi& f, double p) { return f.snap(p, RoundMode::Floor); })
        .def("round_nearest", [](const IdxFraksi& f, double p) { return f.snap(p, RoundMode::Nearest); })
        .def("round_up", [](const IdxFraksi& f, double p) { return f.snap(p, RoundMode::Ceil); });

    nb::class_<FixedTickRule, ITickRule>(m, "FixedTickRule")
        .def(nb::init<Price>(), "tick"_a = 0.01)
        .def("tick_size", &FixedTickRule::tick_size)
        .def("is_valid", &FixedTickRule::is_valid);

    nb::class_<Fill>(m, "Fill")
        .def(nb::init<>())
        .def_rw("side", &Fill::side)
        .def_rw("price", &Fill::price)
        .def_rw("quantity", &Fill::quantity)
        .def_rw("is_maker", &Fill::is_maker)
        .def_rw("order_id", &Fill::order_id)
        .def_rw("symbol", &Fill::symbol)
        .def_rw("timestamp_ns", &Fill::timestamp_ns)
        .def("notional", &Fill::notional);

    nb::class_<IFeeModel>(m, "IFeeModel");
    nb::class_<BpsFeeModel, IFeeModel>(m, "BpsFeeModel")
        .def(nb::init<double, double>(), "buy_bps"_a, "sell_bps"_a)
        .def("calculate_fee", &BpsFeeModel::calculate_fee);

    nb::class_<IdxEquityFeeModel, IFeeModel>(m, "IdxEquityFeeModel")
        .def(nb::init<double, double, double>(),
             "buy_rate"_a = 0.001515, "sell_rate"_a = 0.002515, "min_ticket_fee"_a = 5000.0)
        .def("calculate_fee", &IdxEquityFeeModel::calculate_fee);

    nb::class_<Position>(m, "Position")
        .def_ro("symbol", &Position::symbol)
        .def_ro("quantity", &Position::quantity)
        .def_ro("locked_sell_qty", &Position::locked_sell_qty)
        .def_ro("avg_entry_price", &Position::avg_entry_price)
        .def_ro("last_mark_price", &Position::last_mark_price)
        .def_ro("realized_pnl", &Position::realized_pnl)
        .def_ro("total_fees", &Position::total_fees)
        .def("is_flat", &Position::is_flat)
        .def("available_qty", &Position::available_qty);

    nb::class_<MarketEvent>(m, "MarketEvent")
        .def(nb::init<>())
        .def(nb::init<int64_t, std::string, EventType, Price, Quantity>(),
             "timestamp_ns"_a, "symbol"_a, "event_type"_a, "price"_a = 0.0, "quantity"_a = 0)
        .def_rw("timestamp_ns", &MarketEvent::timestamp_ns)
        .def_rw("symbol", &MarketEvent::symbol)
        .def_rw("event_type", &MarketEvent::event_type)
        .def_rw("price", &MarketEvent::price)
        .def_rw("quantity", &MarketEvent::quantity)
        .def_rw("side", &MarketEvent::side)
        .def_rw("open", &MarketEvent::open)
        .def_rw("high", &MarketEvent::high)
        .def_rw("low", &MarketEvent::low)
        .def_rw("close", &MarketEvent::close)
        .def_rw("volume", &MarketEvent::volume)
        .def_rw("features", &MarketEvent::features)
        .def_rw("market_board", &MarketEvent::market_board);

    nb::class_<TradeRecord>(m, "TradeRecord")
        .def_ro("symbol", &TradeRecord::symbol)
        .def_ro("side", &TradeRecord::side)
        .def_ro("entry_price", &TradeRecord::entry_price)
        .def_ro("exit_price", &TradeRecord::exit_price)
        .def_ro("size", &TradeRecord::size)
        .def_ro("quantity", &TradeRecord::size)
        .def_ro("pnl", &TradeRecord::pnl)
        .def_ro("mfe", &TradeRecord::mfe)
        .def_ro("mae", &TradeRecord::mae)
        .def_ro("holding_seconds", &TradeRecord::holding_seconds)
        .def_ro("exit_reason", &TradeRecord::exit_reason);

    nb::class_<PerformanceMetrics>(m, "PerformanceMetrics")
        .def_ro("total_net_profit", &PerformanceMetrics::total_net_profit)
        .def_ro("gross_profit", &PerformanceMetrics::gross_profit)
        .def_ro("gross_loss", &PerformanceMetrics::gross_loss)
        .def_ro("profit_factor", &PerformanceMetrics::profit_factor)
        .def_ro("recovery_factor", &PerformanceMetrics::recovery_factor)
        .def_ro("expected_payoff", &PerformanceMetrics::expected_payoff)
        .def_ro("payoff_ratio", &PerformanceMetrics::payoff_ratio)
        .def_ro("sharpe_ratio", &PerformanceMetrics::sharpe_ratio)
        .def_ro("sortino_ratio", &PerformanceMetrics::sortino_ratio)
        .def_ro("calmar_ratio", &PerformanceMetrics::calmar_ratio)
        .def_ro("lr_correlation", &PerformanceMetrics::lr_correlation)
        .def_ro("lr_std_error", &PerformanceMetrics::lr_std_error)
        .def_ro("z_score", &PerformanceMetrics::z_score)
        .def_ro("total_trades", &PerformanceMetrics::total_trades)
        .def_ro("win_rate", &PerformanceMetrics::win_rate)
        .def_ro("equity_dd_max_val", &PerformanceMetrics::equity_dd_max_val)
        .def_ro("equity_dd_max_pct", &PerformanceMetrics::equity_dd_max_pct)
        .def_ro("balance_dd_max_pct", &PerformanceMetrics::balance_dd_max_pct)
        .def_ro("total_return", &PerformanceMetrics::total_return)
        .def_ro("cagr", &PerformanceMetrics::cagr);

    nb::class_<PercentileBands>(m, "PercentileBands")
        .def_ro("p05", &PercentileBands::p05)
        .def_ro("p25", &PercentileBands::p25)
        .def_ro("p50", &PercentileBands::p50)
        .def_ro("p75", &PercentileBands::p75)
        .def_ro("p95", &PercentileBands::p95)
        .def_ro("p99", &PercentileBands::p99);

    nb::class_<MonteCarloResult>(m, "MonteCarloResult")
        .def_ro("num_paths", &MonteCarloResult::num_paths)
        .def_ro("num_steps", &MonteCarloResult::num_steps)
        .def_ro("paths", &MonteCarloResult::paths)
        .def_ro("percentile_bands", &MonteCarloResult::percentile_bands)
        .def_ro("drawdown_distribution", &MonteCarloResult::drawdown_distribution)
        .def_ro("ruin_probability", &MonteCarloResult::ruin_probability)
        .def_ro("drawdown_p50", &MonteCarloResult::drawdown_p50)
        .def_ro("drawdown_p95", &MonteCarloResult::drawdown_p95)
        .def_ro("drawdown_p99", &MonteCarloResult::drawdown_p99);

    nb::class_<OrderBook>(m, "OrderBook")
        .def(nb::init<>())
        .def("clear", &OrderBook::clear)
        .def("update_level", &OrderBook::update_level)
        .def("best_bid", &OrderBook::best_bid)
        .def("best_ask", &OrderBook::best_ask)
        .def("mid_price", &OrderBook::mid_price)
        .def("spread", &OrderBook::spread)
        .def("volume_at_price", &OrderBook::volume_at_price);

    nb::class_<StrategyContext>(m, "StrategyContext")
        .def("book", &StrategyContext::book, nb::rv_policy::reference)
        .def("now_ns", &StrategyContext::now_ns)
        .def("cash", &StrategyContext::cash)
        .def("available_cash", &StrategyContext::available_cash)
        .def("realized_balance", &StrategyContext::realized_balance)
        .def("total_equity", &StrategyContext::total_equity)
        .def("mark_to_market", &StrategyContext::mark_to_market)
        .def("flush_orders", &StrategyContext::flush_orders)
        .def("get_position", &StrategyContext::get_position)
        .def("register_instrument", &StrategyContext::register_instrument)
        .def("set_allow_short", &StrategyContext::set_allow_short, "allow"_a = true)
        .def("buy_limit", &StrategyContext::buy_limit,
             "symbol"_a, "price"_a, "qty"_a, "tif"_a = TimeInForce::Day)
        .def("sell_limit", &StrategyContext::sell_limit,
             "symbol"_a, "price"_a, "qty"_a, "tif"_a = TimeInForce::Day)
        .def("cancel_order", &StrategyContext::cancel_order)
        .def("fractional_kelly_qty", &StrategyContext::fractional_kelly_qty,
             "symbol"_a, "price"_a, "win_prob"_a, "payoff_ratio"_a,
             "kelly_fraction"_a = 0.25, "max_allocation_pct"_a = 0.20);

    nb::class_<IStrategy, PyStrategy>(m, "IStrategy")
        .def(nb::init<>())
        .def("on_init", &IStrategy::on_init)
        .def("on_bar", &IStrategy::on_bar)
        .def("on_quote", &IStrategy::on_quote)
        .def("on_trade", &IStrategy::on_trade)
        .def("on_mbo", &IStrategy::on_mbo)
        .def("on_fill", &IStrategy::on_fill)
        .def("on_finish", &IStrategy::on_finish);

    nb::class_<BacktestResult>(m, "BacktestResult")
        .def_ro("timestamps", &BacktestResult::timestamps)
        .def_ro("equity_curve", &BacktestResult::equity_curve)
        .def_ro("balance_curve", &BacktestResult::balance_curve)
        .def_ro("fills", &BacktestResult::fills)
        .def_ro("trades", &BacktestResult::trades)
        .def_ro("metrics", &BacktestResult::metrics)
        .def_ro("events_processed", &BacktestResult::events_processed)
        .def_ro("events_dropped", &BacktestResult::events_dropped)
        .def("run_monte_carlo", &BacktestResult::run_monte_carlo,
             "num_paths"_a = 10000, "ruin_threshold"_a = 0.15, "seed"_a = 42);

    nb::class_<DataSanitizer>(m, "DataSanitizer")
        .def(nb::init<>())
        .def("dropped_count", &DataSanitizer::dropped_count)
        .def("reset", &DataSanitizer::reset);

    nb::class_<BacktestEngine>(m, "BacktestEngine")
        .def(nb::init<double, int64_t>(),
             "initial_cash"_a = 100'000'000.0, "gateway_latency_ns"_a = 0)
        .def("set_fee_model", &BacktestEngine::set_fee_model, nb::keep_alive<1, 2>())
        .def("set_tick_rule", &BacktestEngine::set_tick_rule, nb::keep_alive<1, 2>())
        .def("set_sweep_policy", &BacktestEngine::set_sweep_policy)
        .def("set_sanitizer", &BacktestEngine::set_sanitizer, nb::keep_alive<1, 2>())
        .def("register_instrument", &BacktestEngine::register_instrument)
        .def("context", static_cast<StrategyContext& (BacktestEngine::*)()>(&BacktestEngine::context), nb::rv_policy::reference)
        .def("run_mbo_columns", [](BacktestEngine& self,
                                       const std::string& symbol,
                                       nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> ts,
                                       nb::ndarray<const uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> actions,
                                       nb::ndarray<const uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> sides,
                                       nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> prices,
                                       nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> sizes,
                                       nb::ndarray<const uint64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> order_ids,
                                       IStrategy& strat) {
            size_t n = ts.shape(0);
            return self.run_mbo_columns(
                symbol,
                std::span<const int64_t>(ts.data(), n),
                std::span<const uint8_t>(actions.data(), n),
                std::span<const uint8_t>(sides.data(), n),
                std::span<const double>(prices.data(), n),
                std::span<const int64_t>(sizes.data(), n),
                std::span<const uint64_t>(order_ids.data(), n),
                strat);
        })
        .def("run", [](BacktestEngine& self, const std::vector<MarketEvent>& events, IStrategy& strat) {
            return self.run(events, strat);
        });
}