#include <array>
#include <memory>
#include <vector>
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
#include "curb/core/compact_event.hpp"
#include "curb/core/flat_orderbook.hpp"
#include "curb/core/symbol_registry.hpp"
#include "curb/fee/fee_model.hpp"
#include "curb/feed/data_sanitizer.hpp"
#include "curb/feed/market_feed.hpp"
#include "curb/feed/binary_mmap_feed.hpp"
#include "curb/sim/fast_fifo_queue.hpp"
#include "curb/sim/stochastic_gateway.hpp"
#include "curb/analytics/metrics.hpp"
#include "curb/analytics/monte_carlo.hpp"
#include "curb/analytics/wfo.hpp"
#include "curb/strategy/strategy.hpp"
#include "curb/strategy/context.hpp"
#include "curb/strategy/parameterized_strategy.hpp"
#include "curb/engine.hpp"
#include "curb/tensor_engine.hpp"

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
    NB_TRAMPOLINE(IStrategy, 9);

    void on_init(StrategyContext& ctx) override { CURB_OVERRIDE_CTX(on_init) }
    void on_bar(const MarketEvent& bar, StrategyContext& ctx) override { CURB_OVERRIDE_EVENT_CTX(on_bar, bar) }
    void on_quote(const MarketEvent& quote, StrategyContext& ctx) override { CURB_OVERRIDE_EVENT_CTX(on_quote, quote) }
    void on_trade(const MarketEvent& trade, StrategyContext& ctx) override { CURB_OVERRIDE_EVENT_CTX(on_trade, trade) }
    void on_mbo(const MarketEvent& mbo, StrategyContext& ctx) override { CURB_OVERRIDE_EVENT_CTX(on_mbo, mbo) }
    void on_fill(const Fill& fill, StrategyContext& ctx) override { CURB_OVERRIDE_EVENT_CTX(on_fill, fill) }
    void on_reject(OrderId order_id, RejectReason reason, StrategyContext& ctx) override {
        nanobind::detail::ticket nb_ticket(nb_trampoline, "on_reject", false);
        if (nb_ticket.key.is_valid()) {
            nb_trampoline.base().attr(nb_ticket.key)(
                order_id, reason, nb::cast(&ctx, nb::rv_policy::reference));
        } else {
            IStrategy::on_reject(order_id, reason, ctx);
        }
    }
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
        .value("InsufficientCash", RejectReason::InsufficientCash)
        .value("PoolFull", RejectReason::PoolFull)
        .value("InvalidOrderId", RejectReason::InvalidOrderId);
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
        .def_rw("fee", &Fill::fee)
        .def_rw("multiplier", &Fill::multiplier)
        .def_rw("qty_scale", &Fill::qty_scale)
        .def("notional", &Fill::notional);

    nb::class_<IFeeModel>(m, "IFeeModel");
    nb::class_<BpsFeeModel, IFeeModel>(m, "BpsFeeModel")
        .def(nb::init<double, double>(), "buy_bps"_a, "sell_bps"_a)
        .def("calculate_fee", &BpsFeeModel::calculate_fee);

    nb::class_<IdxEquityFeeModel, IFeeModel>(m, "IdxEquityFeeModel")
        .def(nb::init<double, double, double>(),
             "buy_rate"_a = 0.001515, "sell_rate"_a = 0.002515, "min_ticket_fee"_a = 5000.0)
        .def("calculate_fee", &IdxEquityFeeModel::calculate_fee)
        .def("calculate_incremental_fee", &IdxEquityFeeModel::calculate_incremental_fee,
             "fill"_a, "prior_order_notional"_a);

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
        .def_rw("ara_price", &MarketEvent::ara_price)
        .def_rw("arb_price", &MarketEvent::arb_price)
        .def_rw("prev_close", &MarketEvent::prev_close)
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
        .def_ro("exit_reason", &TradeRecord::exit_reason)
        .def_ro("multiplier", &TradeRecord::multiplier);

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
        .def_ro("cagr", &PerformanceMetrics::cagr)
        .def_ro("turnover", &PerformanceMetrics::turnover);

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
        // reference_internal ties python wrapper lifetime to StrategyContext so temporary chains cannot UAF
        .def("book", &StrategyContext::book, nb::rv_policy::reference_internal)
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
        .def("on_reject", &IStrategy::on_reject)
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

    nb::enum_<IdxArbRegime>(m, "IdxArbRegime")
        .value("AutoByDate", IdxArbRegime::AutoByDate)
        .value("Asymmetric7_Oct2026", IdxArbRegime::Asymmetric7_Oct2026)
        .value("Asymmetric15", IdxArbRegime::Asymmetric15)
        .value("SymmetricLegacy", IdxArbRegime::SymmetricLegacy);

    nb::class_<SanitizeConfig>(m, "SanitizeConfig")
        .def(nb::init<>())
        .def_rw("filter_non_regular_board", &SanitizeConfig::filter_non_regular_board)
        .def_rw("reject_crossed_books", &SanitizeConfig::reject_crossed_books)
        .def_rw("enforce_statutory_bounds", &SanitizeConfig::enforce_statutory_bounds)
        .def_rw("drop_zero_volume_trades", &SanitizeConfig::drop_zero_volume_trades)
        .def_rw("enforce_monotonic_time", &SanitizeConfig::enforce_monotonic_time)
        .def_rw("max_tick_jump_pct", &SanitizeConfig::max_tick_jump_pct)
        .def_rw("max_overnight_gap_pct", &SanitizeConfig::max_overnight_gap_pct)
        .def_rw("arb_regime", &SanitizeConfig::arb_regime);

    nb::class_<DataSanitizer>(m, "DataSanitizer")
        .def(nb::init<SanitizeConfig>(), "config"_a = SanitizeConfig{})
        .def("dropped_count", &DataSanitizer::dropped_count)
        .def("reset", &DataSanitizer::reset);

    nb::class_<BacktestEngine>(m, "BacktestEngine")
        .def("__init__",
             [](BacktestEngine* self,
                double initial_cash,
                int64_t gateway_latency_ns,
                IFeeModel* fee_model,
                ITickRule* tick_rule,
                DataSanitizer* sanitizer) {
                 new (self) BacktestEngine(initial_cash, gateway_latency_ns);
                 if (fee_model) self->set_fee_model(fee_model);
                 if (tick_rule) self->set_tick_rule(tick_rule);
                 if (sanitizer) self->set_sanitizer(sanitizer);
             },
             "initial_cash"_a = 100'000'000.0,
             "gateway_latency_ns"_a = 0,
             "fee_model"_a = nb::none(),
             "tick_rule"_a = nb::none(),
             "sanitizer"_a = nb::none(),
             nb::keep_alive<1, 4>(),
             nb::keep_alive<1, 5>(),
             nb::keep_alive<1, 6>())
        .def("set_fee_model", &BacktestEngine::set_fee_model, nb::keep_alive<1, 2>())
        .def("set_tick_rule", &BacktestEngine::set_tick_rule, nb::keep_alive<1, 2>())
        .def("set_sweep_policy", &BacktestEngine::set_sweep_policy)
        .def("set_sanitizer", &BacktestEngine::set_sanitizer, nb::keep_alive<1, 2>())
        .def("register_instrument", &BacktestEngine::register_instrument)
        .def("context", static_cast<StrategyContext& (BacktestEngine::*)()>(&BacktestEngine::context), nb::rv_policy::reference_internal)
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

    nb::class_<OrderRequest>(m, "OrderRequest")
        .def(nb::init<>())
        .def_rw("order_id", &OrderRequest::order_id)
        .def_rw("symbol", &OrderRequest::symbol)
        .def_rw("side", &OrderRequest::side)
        .def_rw("order_type", &OrderRequest::order_type)
        .def_rw("tif", &OrderRequest::tif)
        .def_rw("price", &OrderRequest::price)
        .def_rw("quantity", &OrderRequest::quantity)
        .def_rw("explicit_queue_ahead", &OrderRequest::explicit_queue_ahead)
        .def_rw("queue_number", &OrderRequest::queue_number)
        .def_rw("timestamp_ns", &OrderRequest::timestamp_ns)
        .def_rw("symbol_id", &OrderRequest::symbol_id);

    nb::enum_<CompactAction>(m, "CompactAction")
        .value("Unknown", CompactAction::Unknown)
        .value("Add", CompactAction::Add)
        .value("Cancel", CompactAction::Cancel)
        .value("Modify", CompactAction::Modify)
        .value("Execute", CompactAction::Execute)
        .value("Trade", CompactAction::Trade)
        .value("Reset", CompactAction::Reset);

    nb::enum_<CompactSide>(m, "CompactSide")
        .value("Buy", CompactSide::Buy)
        .value("Sell", CompactSide::Sell);

    nb::enum_<CompactBoard>(m, "CompactBoard")
        .value("Regular", CompactBoard::Regular)
        .value("Negotiated", CompactBoard::Negotiated)
        .value("Cash", CompactBoard::Cash);

    nb::class_<CompactMarketEvent>(m, "CompactMarketEvent")
        .def(nb::init<>())
        .def_rw("timestamp_ns", &CompactMarketEvent::timestamp_ns)
        .def_rw("order_id", &CompactMarketEvent::order_id)
        .def_rw("price_ticks", &CompactMarketEvent::price_ticks)
        .def_rw("quantity", &CompactMarketEvent::quantity)
        .def_rw("symbol_id", &CompactMarketEvent::symbol_id)
        .def_rw("action", &CompactMarketEvent::action)
        .def_rw("side", &CompactMarketEvent::side)
        .def_rw("board", &CompactMarketEvent::board)
        .def_rw("flags", &CompactMarketEvent::flags);

    nb::class_<FlatOrderBook>(m, "FlatOrderBook")
        .def(nb::init<>())
        .def_ro_static("NO_TICK", &FlatOrderBook::NO_TICK)
        .def("init_bounds", &FlatOrderBook::init_bounds, "min_tick"_a, "max_tick"_a)
        .def("set_level", &FlatOrderBook::set_level, "side"_a, "price_tick"_a, "qty"_a, "order_count"_a = 0)
        .def("apply_delta", &FlatOrderBook::apply_delta, "side"_a, "price_tick"_a, "delta_qty"_a, "delta_orders"_a = 0)
        .def("clear_level", &FlatOrderBook::clear_level, "side"_a, "price_tick"_a)
        .def("has_bid", &FlatOrderBook::has_bid)
        .def("has_ask", &FlatOrderBook::has_ask)
        .def("is_crossed", &FlatOrderBook::is_crossed)
        .def("best_bid_tick", &FlatOrderBook::best_bid_tick)
        .def("best_ask_tick", &FlatOrderBook::best_ask_tick)
        .def("best_bid_volume", &FlatOrderBook::best_bid_volume)
        .def("best_ask_volume", &FlatOrderBook::best_ask_volume)
        .def("volume_at_tick", &FlatOrderBook::volume_at_tick, "side"_a, "price_tick"_a)
        .def("orders_at_tick", &FlatOrderBook::orders_at_tick, "side"_a, "price_tick"_a)
        .def("order_count_at_tick", &FlatOrderBook::orders_at_tick, "side"_a, "price_tick"_a)
        .def("mid_tick", &FlatOrderBook::mid_tick)
        .def("spread_ticks", &FlatOrderBook::spread_ticks)
        .def("clear", &FlatOrderBook::clear);

    nb::class_<SymbolRegistry>(m, "SymbolRegistry")
        .def(nb::init<>())
        .def("intern", [](SymbolRegistry& self, const std::string& symbol) {
            return self.intern(symbol);
        }, "symbol"_a)
        .def("lookup", [](const SymbolRegistry& self, uint16_t id) -> std::string {
            return std::string(self.lookup(id));
        }, "id"_a)
        .def("symbol_of", [](const SymbolRegistry& self, uint16_t id) -> std::string {
            return std::string(self.symbol_of(id));
        }, "id"_a)
        .def("find_id", [](const SymbolRegistry& self, const std::string& symbol) -> std::optional<uint16_t> {
            return self.find_id(symbol);
        }, "symbol"_a)
        .def("size", &SymbolRegistry::size)
        .def("clear", &SymbolRegistry::clear);

    nb::class_<FastFifoQueueMatcher>(m, "FastFifoQueueMatcher")
        .def(nb::init<SweepPolicy>(), "sweep_policy"_a = SweepPolicy::Optimistic)
        .def("submit_order", &FastFifoQueueMatcher::submit_order, "req"_a)
        .def("on_market_trade", [](FastFifoQueueMatcher& self,
                                   uint16_t symbol_id,
                                   Price trade_price,
                                   Quantity trade_volume,
                                   int64_t timestamp_ns) {
            std::array<Fill, FastFifoQueueMatcher::MAX_ACTIVE_ORDERS> buf{};
            size_t n = self.on_market_trade(symbol_id, trade_price, trade_volume, timestamp_ns, buf);
            std::vector<Fill> out;
            out.reserve(n);
            for (size_t i = 0; i < n; ++i) {
                out.push_back(std::move(buf[i]));
            }
            return out;
        }, "symbol_id"_a, "trade_price"_a, "trade_volume"_a, "timestamp_ns"_a)
        .def("on_level_cancel", [](FastFifoQueueMatcher& self,
                                   uint16_t symbol_id,
                                   Side side,
                                   Price price,
                                   Quantity canceled_qty,
                                   Quantity level_depth,
                                   double vpin) {
            self.on_level_cancel(symbol_id, side, price, canceled_qty, level_depth, vpin);
        }, "symbol_id"_a, "side"_a, "price"_a, "canceled_qty"_a, "level_depth"_a, "vpin"_a = 0.0)
        .def("cancel_order", &FastFifoQueueMatcher::cancel_order, "order_id"_a)
        .def("set_sweep_policy", &FastFifoQueueMatcher::set_sweep_policy, "policy"_a);

    nb::enum_<GatewayMode>(m, "GatewayMode")
        .value("ZeroLatency", GatewayMode::ZeroLatency)
        .value("RealisticStochastic", GatewayMode::RealisticStochastic);

    nb::class_<StochasticGateway>(m, "StochasticGateway")
        .def(nb::init<GatewayMode, uint64_t>(), "mode"_a = GatewayMode::ZeroLatency, "seed"_a = 42)
        .def("sample_wire_latency_ns", &StochasticGateway::sample_wire_latency_ns, "distance_km"_a = 0)
        .def("sample_matching_jitter_ns", &StochasticGateway::sample_matching_jitter_ns)
        .def("total_latency_ns", &StochasticGateway::total_latency_ns, "distance_km"_a = 0)
        .def("mode", &StochasticGateway::mode)
        .def("set_mode", &StochasticGateway::set_mode, "mode"_a)
        .def("set_seed", &StochasticGateway::set_seed, "seed"_a);

    nb::class_<BinaryMmapFeed>(m, "BinaryMmapFeed")
        .def(nb::init<const std::string&>(), "path"_a)
        .def("total_events", &BinaryMmapFeed::total_events)
        .def("has_next", &BinaryMmapFeed::has_next)
        .def("has_header", &BinaryMmapFeed::has_header)
        .def("current_index", &BinaryMmapFeed::current_index)
        .def("at", &BinaryMmapFeed::at, "index"_a)
        .def("next", &BinaryMmapFeed::next, nb::rv_policy::reference_internal)
        .def("peek", &BinaryMmapFeed::peek, nb::rv_policy::reference_internal)
        .def("seek_to", &BinaryMmapFeed::seek_to, "index"_a)
        .def("reset", &BinaryMmapFeed::reset);

    nb::enum_<ExecutionAction>(m, "ExecutionAction")
        .value("Hold", ExecutionAction::Hold)
        .value("PassiveLimit", ExecutionAction::PassiveLimit)
        .value("AggressiveSweep", ExecutionAction::AggressiveSweep);

    nb::class_<ParameterizedStrategyConfig>(m, "ParameterizedStrategyConfig")
        .def(nb::init<>())
        .def_rw("shark_score_entry_long", &ParameterizedStrategyConfig::shark_score_entry_long)
        .def_rw("shark_score_entry_short", &ParameterizedStrategyConfig::shark_score_entry_short)
        .def_rw("shark_score_exit_long", &ParameterizedStrategyConfig::shark_score_exit_long)
        .def_rw("shark_score_exit_short", &ParameterizedStrategyConfig::shark_score_exit_short)
        .def_rw("min_cushion_ratio", &ParameterizedStrategyConfig::min_cushion_ratio)
        .def_rw("min_ofi", &ParameterizedStrategyConfig::min_ofi)
        .def_rw("take_profit_1", &ParameterizedStrategyConfig::take_profit_1)
        .def_rw("take_profit_2", &ParameterizedStrategyConfig::take_profit_2)
        .def_rw("stop_loss", &ParameterizedStrategyConfig::stop_loss)
        .def_rw("breakeven_trigger", &ParameterizedStrategyConfig::breakeven_trigger)
        .def_rw("breakeven_offset", &ParameterizedStrategyConfig::breakeven_offset)
        .def_rw("fixed_order_quantity", &ParameterizedStrategyConfig::fixed_order_quantity)
        .def_rw("max_position_pct", &ParameterizedStrategyConfig::max_position_pct)
        .def_rw("use_ev_router", &ParameterizedStrategyConfig::use_ev_router)
        .def_rw("allow_short", &ParameterizedStrategyConfig::allow_short)
        .def_rw("max_holding_bars", &ParameterizedStrategyConfig::max_holding_bars);

    nb::class_<ParameterizedStrategy, IStrategy>(m, "ParameterizedStrategy")
        .def(nb::init<ParameterizedStrategyConfig>(), "config"_a = ParameterizedStrategyConfig{})
        .def("calculate_shark_score", &ParameterizedStrategy::calculate_shark_score,
             "bid_vol"_a, "ask_vol"_a, "ofi"_a, "broker_momentum"_a)
        .def("evaluate_ev_routing", &ParameterizedStrategy::evaluate_ev_routing,
             "side"_a, "best_bid"_a, "best_ask"_a, "fill_prob"_a, "expected_alpha"_a)
        .def("is_breakeven_active", &ParameterizedStrategy::is_breakeven_active, "symbol"_a)
        .def("effective_stop_price", &ParameterizedStrategy::effective_stop_price, "symbol"_a)
        .def("config", &ParameterizedStrategy::config)
        .def("set_config", &ParameterizedStrategy::set_config, "config"_a);

    nb::class_<WfoFold>(m, "WfoFold")
        .def_ro("fold_id", &WfoFold::fold_id)
        .def_ro("train_start", &WfoFold::train_start)
        .def_ro("train_end", &WfoFold::train_end)
        .def_ro("test_start", &WfoFold::test_start)
        .def_ro("test_end", &WfoFold::test_end);

    nb::class_<WfoFoldResult>(m, "WfoFoldResult")
        .def_ro("fold_id", &WfoFoldResult::fold_id)
        .def_ro("train_start", &WfoFoldResult::train_start)
        .def_ro("train_end", &WfoFoldResult::train_end)
        .def_ro("test_start", &WfoFoldResult::test_start)
        .def_ro("test_end", &WfoFoldResult::test_end)
        .def_ro("best_config_index", &WfoFoldResult::best_config_index)
        .def_ro("is_metrics", &WfoFoldResult::is_metrics)
        .def_ro("oos_metrics", &WfoFoldResult::oos_metrics);

    m.def("generate_wfo_folds", &generate_wfo_folds,
          "total_size"_a, "train_window"_a, "test_window"_a,
          "step_size"_a = 0, "anchored"_a = false, "purge_gap"_a = 0, "embargo_gap"_a = 0);

    nb::class_<TensorEngineConfig>(m, "TensorEngineConfig")
        .def(nb::init<>())
        .def_rw("initial_cash", &TensorEngineConfig::initial_cash)
        .def_rw("tick_value", &TensorEngineConfig::tick_value)
        .def_rw("min_tick", &TensorEngineConfig::min_tick)
        .def_rw("max_tick", &TensorEngineConfig::max_tick)
        .def_rw("gateway_mode", &TensorEngineConfig::gateway_mode)
        .def_rw("gateway_seed", &TensorEngineConfig::gateway_seed)
        .def_rw("gateway_distance_km", &TensorEngineConfig::gateway_distance_km)
        .def_rw("sweep_policy", &TensorEngineConfig::sweep_policy)
        .def_rw("default_spec", &TensorEngineConfig::default_spec)
        .def_rw("use_idx_tick_rule", &TensorEngineConfig::use_idx_tick_rule)
        .def_rw("buy_fee_rate", &TensorEngineConfig::buy_fee_rate)
        .def_rw("sell_fee_rate", &TensorEngineConfig::sell_fee_rate)
        .def_rw("min_ticket_fee", &TensorEngineConfig::min_ticket_fee)
        .def_rw("periods_per_year", &TensorEngineConfig::periods_per_year)
        .def_rw("risk_free_rate", &TensorEngineConfig::risk_free_rate)
        .def_rw("record_equity_curve", &TensorEngineConfig::record_equity_curve);

    nb::class_<TensorEngineResult>(m, "TensorEngineResult")
        .def_ro("timestamps", &TensorEngineResult::timestamps)
        .def_ro("equity_curve", &TensorEngineResult::equity_curve)
        .def_ro("balance_curve", &TensorEngineResult::balance_curve)
        .def_ro("trades", &TensorEngineResult::trades)
        .def_ro("metrics", &TensorEngineResult::metrics)
        .def_ro("events_processed", &TensorEngineResult::events_processed)
        .def_ro("total_fills", &TensorEngineResult::total_fills);

    nb::class_<TensorEngine>(m, "TensorEngine")
        .def(nb::init<TensorEngineConfig>(), "config"_a = TensorEngineConfig{})
        .def("run", [](TensorEngine& self, const BinaryMmapFeed& feed, const ParameterizedStrategyConfig& cfg) {
            return self.run(feed, cfg);
        }, "feed"_a, "strategy_config"_a = ParameterizedStrategyConfig{})
        .def("run_slice", [](TensorEngine& self, const BinaryMmapFeed& feed, size_t start_idx, size_t end_idx, const ParameterizedStrategyConfig& cfg) {
            return self.run_slice(feed, start_idx, end_idx, cfg);
        }, "feed"_a, "start_idx"_a, "end_idx"_a, "strategy_config"_a = ParameterizedStrategyConfig{});

    m.def("run_parallel_wfo", [](const std::vector<ParameterizedStrategyConfig>& configs,
                                 const std::string& data_path,
                                 size_t train_window,
                                 size_t test_window,
                                 size_t step_size,
                                 bool anchored,
                                 size_t purge_gap,
                                 size_t embargo_gap,
                                 double initial_cash,
                                 size_t num_threads,
                                 GatewayMode gateway_mode,
                                 uint64_t gateway_seed) {
        nb::gil_scoped_release release;
        if (configs.empty()) {
            return std::vector<WfoFoldResult>{};
        }

        BinaryMmapFeed feed(data_path);
        auto folds = generate_wfo_folds(
            feed.total_events(), train_window, test_window, step_size, anchored, purge_gap, embargo_gap);
        if (folds.empty()) {
            return std::vector<WfoFoldResult>{};
        }

        TensorEngineConfig base_cfg{};
        base_cfg.initial_cash = initial_cash;
        base_cfg.gateway_mode = gateway_mode;
        base_cfg.gateway_seed = gateway_seed;
        base_cfg.record_equity_curve = true;

        std::vector<std::pair<size_t, size_t>> is_tasks;
        is_tasks.reserve(folds.size() * configs.size());
        for (size_t f = 0; f < folds.size(); ++f) {
            for (size_t c = 0; c < configs.size(); ++c) {
                is_tasks.emplace_back(f, c);
            }
        }

        // evaluate every (fold, config) in-sample slice across threads sharing one read-only mmap
        auto is_results = parallel_map<std::pair<size_t, size_t>>(
            is_tasks,
            [&](const std::pair<size_t, size_t>& task, size_t) {
                const auto& fold = folds[task.first];
                TensorEngine engine(base_cfg);
                return engine.run_slice(feed, fold.train_start, fold.train_end, configs[task.second]).metrics;
            },
            num_threads);

        std::vector<size_t> best_cfg_idx(folds.size(), 0);
        for (size_t f = 0; f < folds.size(); ++f) {
            size_t best_c = 0;
            for (size_t c = 1; c < configs.size(); ++c) {
                const auto& cand = is_results[f * configs.size() + c];
                const auto& cur = is_results[f * configs.size() + best_c];
                if (cand.sharpe_ratio > cur.sharpe_ratio ||
                    (cand.sharpe_ratio == cur.sharpe_ratio && cand.total_net_profit > cur.total_net_profit)) {
                    best_c = c;
                }
            }
            best_cfg_idx[f] = best_c;
        }

        std::vector<size_t> fold_indices(folds.size());
        for (size_t f = 0; f < folds.size(); ++f) fold_indices[f] = f;

        auto oos_results = parallel_map<size_t>(
            fold_indices,
            [&](size_t f, size_t) {
                const auto& fold = folds[f];
                size_t best_c = best_cfg_idx[f];
                TensorEngine engine(base_cfg);
                auto oos_metrics = engine.run_slice(feed, fold.test_start, fold.test_end, configs[best_c]).metrics;
                return WfoFoldResult{
                    fold.fold_id,
                    fold.train_start,
                    fold.train_end,
                    fold.test_start,
                    fold.test_end,
                    best_c,
                    is_results[f * configs.size() + best_c],
                    oos_metrics
                };
            },
            num_threads);

        return oos_results;
    }, "configs"_a, "data_path"_a, "train_window"_a, "test_window"_a,
       "step_size"_a = 0, "anchored"_a = false, "purge_gap"_a = 0, "embargo_gap"_a = 0,
       "initial_cash"_a = 100'000'000.0, "num_threads"_a = 0,
       "gateway_mode"_a = GatewayMode::ZeroLatency, "gateway_seed"_a = 42);

    m.def("run_parallel_grid", [](const std::vector<ParameterizedStrategyConfig>& configs,
                                  const std::vector<std::string>& data_paths,
                                  double initial_cash,
                                  size_t num_threads,
                                  GatewayMode gateway_mode,
                                  uint64_t gateway_seed) {
        nb::gil_scoped_release release;

        // map each unique data file once and share across worker threads
        std::vector<std::unique_ptr<BinaryMmapFeed>> feeds;
        feeds.reserve(data_paths.size());
        for (const auto& path : data_paths) {
            feeds.push_back(std::make_unique<BinaryMmapFeed>(path));
        }

        std::vector<std::pair<size_t, size_t>> tasks;
        tasks.reserve(configs.size() * feeds.size());
        for (size_t c = 0; c < configs.size(); ++c) {
            for (size_t d = 0; d < feeds.size(); ++d) {
                tasks.emplace_back(c, d);
            }
        }

        TensorEngineConfig base_cfg{};
        base_cfg.initial_cash = initial_cash;
        base_cfg.gateway_mode = gateway_mode;
        base_cfg.gateway_seed = gateway_seed;

        return parallel_map<std::pair<size_t, size_t>>(
            tasks,
            [&](const std::pair<size_t, size_t>& task, size_t) {
                TensorEngine engine(base_cfg);
                return engine.run(*feeds[task.second], configs[task.first]).metrics;
            },
            num_threads);
    }, "configs"_a, "data_paths"_a, "initial_cash"_a = 100'000'000.0, "num_threads"_a = 0,
       "gateway_mode"_a = GatewayMode::ZeroLatency, "gateway_seed"_a = 42);
}
