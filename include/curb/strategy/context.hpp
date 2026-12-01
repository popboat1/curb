#pragma once

#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include "curb/core/types.hpp"
#include "curb/core/fraksi.hpp"
#include "curb/core/orderbook.hpp"
#include "curb/core/position.hpp"
#include "curb/fee/fee_model.hpp"
#include "curb/feed/market_feed.hpp"
#include "curb/feed/pit_store.hpp"
#include "curb/sim/fifo_queue.hpp"
#include "curb/sim/simulated_gateway.hpp"
#include "curb/strategy/async_inference_pipeline.hpp"
#include "curb/strategy/rate_limiter.hpp"
#include "curb/strategy/strategy.hpp"

namespace curb {

// execution and state context passed to strategy callbacks
class StrategyContext {
private:
    struct SymbolSimState {
        OrderBook book;
        FifoQueueMatcher matcher;
        SimulatedGateway gateway;
        InstrumentSpec spec{};
        bool has_spec{false};

        explicit SymbolSimState(const std::string& sym = "",
                                int64_t latency_ns = 0,
                                SweepPolicy sweep_policy = SweepPolicy::Optimistic)
            : book(sym), matcher(sweep_policy), gateway(latency_ns) {}
    };

    Timestamp now_ns_{0};
    OrderId next_order_id_{1};
    Portfolio portfolio_;
    int64_t gateway_latency_ns_{0};
    SweepPolicy sweep_policy_{SweepPolicy::Optimistic};
    PointInTimeStore pit_store_;
    AsyncInferencePipeline inference_pipeline_;
    const IFeeModel* fee_model_{nullptr};
    const ITickRule* tick_rule_{nullptr};
    RateLimiter* order_rate_limiter_{nullptr};
    bool allow_short_{false};
    std::unordered_map<std::string, SymbolSimState> symbols_;
    std::vector<Fill> fill_history_;

    SymbolSimState& ensure_symbol(const std::string& symbol) {
        auto it = symbols_.find(symbol);
        if (it == symbols_.end()) {
            it = symbols_.emplace(symbol, SymbolSimState(symbol, gateway_latency_ns_, sweep_policy_)).first;
        }
        return it->second;
    }

    void process_fill(Fill fill, IStrategy& strategy) {
        InstrumentSpec spec = portfolio_.get_spec(fill.symbol);
        fill.multiplier = spec.multiplier;
        fill.qty_scale = spec.qty_scale();
        fill.fee = portfolio_.on_fill(fill, fee_model_);
        fill_history_.push_back(fill);
        strategy.on_fill(fill, *this);
    }

    void flush_gateway_and_inference(Timestamp up_to_ns, IStrategy& strategy) {
        // 1. deliver any completed async ml inferences up to up_to_ns
        auto ready_inferences = inference_pipeline_.poll_ready(up_to_ns);
        for (const auto& res : ready_inferences) {
            now_ns_ = res.ready_time_ns;
            strategy.on_inference_ready(res, *this);
        }

        // 2. advance simulated gateway for each symbol book
        for (auto& [sym, state] : symbols_) {
            const InstrumentSpec* spec_ptr = state.has_spec ? &state.spec : nullptr;
            auto step_res = state.gateway.advance_to(up_to_ns, state.book, state.matcher, spec_ptr, tick_rule_);
            for (OrderId canceled_id : step_res.canceled_orders) {
                portfolio_.release_order_reservation(canceled_id);
            }
            for (const auto& rej : step_res.rejections) {
                portfolio_.release_order_reservation(rej.first);
                strategy.on_reject(rej.first, rej.second, *this);
            }
            for (auto fill : step_res.taker_fills) {
                if (fill.symbol.empty()) fill.symbol = sym;
                process_fill(fill, strategy);
            }
        }
    }

public:
    StrategyContext(const StrategyContext&) = delete;
    StrategyContext& operator=(const StrategyContext&) = delete;

    explicit StrategyContext(double initial_cash = 100'000'000.0,
                             int64_t gateway_latency_ns = 0)
        : portfolio_(initial_cash),
          gateway_latency_ns_(gateway_latency_ns) {}

    // configuration setters
    void set_fee_model(const IFeeModel* fee_model) noexcept { fee_model_ = fee_model; }
    const IFeeModel* fee_model() const noexcept { return fee_model_; }
    void set_tick_rule(const ITickRule* tick_rule) noexcept { tick_rule_ = tick_rule; }
    const ITickRule* tick_rule() const noexcept { return tick_rule_; }
    void set_order_rate_limiter(RateLimiter* limiter) noexcept { order_rate_limiter_ = limiter; }
    void set_allow_short(bool allow) noexcept { allow_short_ = allow; }
    void set_gateway_latency_ns(int64_t latency_ns) noexcept { gateway_latency_ns_ = latency_ns; for (auto& [s, st] : symbols_) st.gateway.set_latency_ns(latency_ns); }
    void set_sweep_policy(SweepPolicy policy) noexcept { sweep_policy_ = policy; for (auto& [s, st] : symbols_) st.matcher.set_sweep_policy(policy); }

    void configure_async_inference(const IMlModel* model,
                                   int64_t latency_ns,
                                   RateLimiter* limiter = nullptr) noexcept {
        inference_pipeline_.set_model(model);
        inference_pipeline_.set_default_latency_ns(latency_ns);
        inference_pipeline_.set_rate_limiter(limiter);
    }

    void register_instrument(const InstrumentSpec& spec) {
        portfolio_.register_instrument(spec);
        auto& state = ensure_symbol(spec.symbol);
        state.spec = spec;
        state.has_spec = true;
    }

    // state accessors
    Timestamp now_ns() const noexcept { return now_ns_; }
    void set_now_ns(Timestamp ts) noexcept { now_ns_ = ts; }

    Portfolio& portfolio() noexcept { return portfolio_; }
    const Portfolio& portfolio() const noexcept { return portfolio_; }
    double cash() const noexcept { return portfolio_.cash(); }
    double available_cash() const noexcept { return portfolio_.available_cash(); }
    double realized_balance() const noexcept { return portfolio_.realized_balance(); }
    double total_equity() const noexcept { return portfolio_.total_equity(); }
    void mark_to_market(const std::string& symbol, Price price) { portfolio_.mark_to_market(symbol, price); }
    void flush_orders(IStrategy& strategy) { flush_gateway_and_inference(now_ns_, strategy); }
    Position get_position(const std::string& symbol) const { return portfolio_.get_position(symbol); }
    const std::vector<Fill>& fill_history() const noexcept { return fill_history_; }

    OrderBook& book(const std::string& symbol) { return ensure_symbol(symbol).book; }
    const OrderBook* find_book(const std::string& symbol) const noexcept {
        auto it = symbols_.find(symbol);
        return (it != symbols_.end()) ? &it->second.book : nullptr;
    }

    PointInTimeStore& pit_store() noexcept { return pit_store_; }
    const PointInTimeStore& pit_store() const noexcept { return pit_store_; }

    // zero-lookahead point-in-time alternative data lookup at current virtual clock
    std::optional<std::vector<double>> get_alt_data(const std::string& symbol,
                                                    const std::string& category) const {
        return pit_store_.get_as_of(symbol, category, now_ns_);
    }

    // fractional kelly position sizing helper
    Quantity fractional_kelly_qty(const std::string& symbol,
                                  Price price,
                                  double win_prob,
                                  double payoff_ratio,
                                  double kelly_fraction = 0.25,
                                  double max_allocation_pct = 0.20) const noexcept {
        return portfolio_.fractional_kelly_qty(
            symbol, price, win_prob, payoff_ratio, kelly_fraction, max_allocation_pct);
    }

    // submits an order request with rate-limit, synchronous pre-trade checks, and reservation
    std::pair<OrderId, RejectReason> submit_order(OrderRequest req) {
        if (req.order_id == 0) req.order_id = next_order_id_++;
        if (req.timestamp_ns == 0) req.timestamp_ns = now_ns_;

        auto& state = ensure_symbol(req.symbol);

        if (order_rate_limiter_ && !order_rate_limiter_->try_acquire(now_ns_)) {
            return {req.order_id, RejectReason::SessionClosed};
        }

        // validate qty, price, lot, bounds, and tick synchronously before locking cash or shares
        if (req.quantity <= 0 ||
            (req.order_type == OrderType::Limit && (!std::isfinite(req.price) || req.price <= 0.0))) {
            return {req.order_id, RejectReason::InvalidPriceOrQty};
        }
        if (state.has_spec) {
            if (!state.spec.is_valid_lot(req.quantity)) {
                return {req.order_id, RejectReason::InvalidLot};
            }
            if (req.order_type == OrderType::Limit && !state.spec.limits.is_within_bounds(req.price)) {
                return {req.order_id, RejectReason::PriceOutOfLimits};
            }
        }
        if (tick_rule_ && req.order_type == OrderType::Limit && !tick_rule_->is_valid(req.price)) {
            return {req.order_id, RejectReason::InvalidTick};
        }

        // estimate reservation price for market orders from top of book
        OrderRequest reserve_req = req;
        if (reserve_req.order_type == OrderType::Market && reserve_req.price <= 0.0) {
            const auto& bk = state.book;
            reserve_req.price = (req.side == Side::Buy) ? bk.best_ask() : bk.best_bid();
        }
        if (reserve_req.side == Side::Buy && (!std::isfinite(reserve_req.price) || reserve_req.price <= 0.0)) {
            return {req.order_id, RejectReason::InvalidPriceOrQty};
        }

        InstrumentSpec spec = state.has_spec ? state.spec : portfolio_.get_spec(req.symbol);
        double est_fee = 0.0;
        if (fee_model_ && reserve_req.price > 0.0) {
            Fill est_fill{req.side, reserve_req.price, req.quantity,
                          req.order_type == OrderType::Limit, req.order_id, req.symbol, now_ns_,
                          0.0, spec.multiplier, spec.qty_scale()};
            est_fee = std::max(0.0, fee_model_->calculate_fee(est_fill));
        }

        if (!portfolio_.reserve_for_order(reserve_req, est_fee, allow_short_)) {
            return {req.order_id, RejectReason::InsufficientCash};
        }

        state.gateway.send_order(req);
        return {req.order_id, RejectReason::None};
    }

    std::pair<OrderId, RejectReason> buy_limit(const std::string& symbol,
                                               Price price,
                                               Quantity qty,
                                               TimeInForce tif = TimeInForce::Day) {
        OrderRequest req{0, symbol, Side::Buy, OrderType::Limit, tif, price, qty, std::nullopt, 0, now_ns_};
        return submit_order(std::move(req));
    }

    std::pair<OrderId, RejectReason> sell_limit(const std::string& symbol,
                                                Price price,
                                                Quantity qty,
                                                TimeInForce tif = TimeInForce::Day) {
        OrderRequest req{0, symbol, Side::Sell, OrderType::Limit, tif, price, qty, std::nullopt, 0, now_ns_};
        return submit_order(std::move(req));
    }

    bool cancel_order(const std::string& symbol, OrderId order_id) {
        ensure_symbol(symbol);
        // hold cash/share locks until cancel reaches exchange gateway
        ensure_symbol(symbol).gateway.send_cancel(order_id, now_ns_);
        return true;
    }

    std::optional<uint64_t> request_async_inference(const std::string& symbol,
                                                    Price trigger_price,
                                                    std::span<const double> features,
                                                    std::optional<int64_t> custom_latency_ns = std::nullopt) {
        return inference_pipeline_.request_inference(
            symbol, now_ns_, trigger_price, features, custom_latency_ns);
    }

    // advances virtual clock to ev.timestamp_ns, processes in-flight events, updates book/matcher, and fires callbacks
    void step_event(const MarketEvent& ev, IStrategy& strategy) {
        // 1. process any inferences or gateway commands that arrived before or at ev.timestamp_ns
        flush_gateway_and_inference(ev.timestamp_ns, strategy);
        now_ns_ = ev.timestamp_ns;

        auto& state = ensure_symbol(ev.symbol);
        if (ev.has_ara_arb()) {
            state.spec.limits = ev.limits();
        }

        // 2. update book, matcher, and mark-to-market price before strategy callback
        switch (ev.event_type) {
            case EventType::Bar: {
                Price mark_px = (ev.close > 0.0) ? ev.close : ev.price;
                Quantity bar_vol = (ev.volume > 0) ? ev.volume : ev.quantity;
                if (mark_px > 0.0 && bar_vol > 0) {
                    auto fills = state.matcher.on_market_trade(ev.symbol, mark_px, bar_vol, ev.timestamp_ns);
                    for (auto& f : fills) {
                        process_fill(f, strategy);
                    }
                }
                portfolio_.mark_to_market(ev.symbol, mark_px);
                strategy.on_bar(ev, *this);
                break;
            }
            case EventType::Quote: {
                state.book.update_level(ev.side, ev.price, ev.quantity);
                state.matcher.on_level_update(ev.symbol, ev.side, ev.price, ev.quantity);
                if (state.book.best_bid() > 0.0 && state.book.best_ask() > 0.0) {
                    portfolio_.mark_to_market(ev.symbol, state.book.mid_price());
                }
                strategy.on_quote(ev, *this);
                break;
            }
            case EventType::Trade: {
                auto fills = state.matcher.on_market_trade(ev.symbol, ev.price, ev.quantity, ev.timestamp_ns);
                for (auto& f : fills) {
                    process_fill(f, strategy);
                }
                portfolio_.mark_to_market(ev.symbol, ev.price);
                strategy.on_trade(ev, *this);
                break;
            }
            case EventType::Mbo: {
                if (ev.mbo_action == MboAction::Reset) {
                    state.book.clear();
                } else if (ev.mbo_action == MboAction::Add) {
                    if (ev.price > 0.0 && std::isfinite(ev.price) && ev.quantity > 0) {
                        state.book.add_order(ev.order_id, ev.side, ev.price, ev.quantity);
                    }
                } else if (ev.mbo_action == MboAction::Modify) {
                    if (ev.price > 0.0 && std::isfinite(ev.price)) {
                        state.book.modify_order(ev.order_id, ev.price, ev.quantity);
                    }
                } else if (ev.mbo_action == MboAction::Cancel) {
                    state.book.cancel_order(ev.order_id, ev.quantity);
                } else if (ev.mbo_action == MboAction::Trade) {
                    if (ev.price > 0.0 && std::isfinite(ev.price) && ev.quantity > 0) {
                        auto fills = state.matcher.on_market_trade(ev.symbol, ev.price, ev.quantity, ev.timestamp_ns);
                        for (auto& f : fills) {
                            process_fill(f, strategy);
                        }
                        portfolio_.mark_to_market(ev.symbol, ev.price);
                    }
                } else if (ev.mbo_action == MboAction::Execute) {
                    if (ev.price > 0.0 && std::isfinite(ev.price)) {
                        portfolio_.mark_to_market(ev.symbol, ev.price);
                    }
                }
                if (ev.price > 0.0 && std::isfinite(ev.price) && state.book.mode() != BookMode::Unset) {
                    state.matcher.on_level_update(
                        ev.symbol, ev.side, ev.price, state.book.volume_at_price(ev.side, ev.price));
                }
                if (ev.mbo_action == MboAction::Trade && ev.price > 0.0 && std::isfinite(ev.price) && ev.quantity > 0) {
                    strategy.on_trade(ev, *this);
                }
                strategy.on_mbo(ev, *this);
                break;
            }
            case EventType::AltData: {
                pit_store_.update(ev.symbol, ev.market_board, ev.timestamp_ns, ev.timestamp_ns, ev.features);
                break;
            }
        }

        // 3. flush any 0-latency orders or 0-latency inferences emitted during the callback
        flush_gateway_and_inference(now_ns_, strategy);
    }
};

} // namespace curb