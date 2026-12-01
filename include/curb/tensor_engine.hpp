#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>
#include "curb/analytics/metrics.hpp"
#include "curb/core/compact_event.hpp"
#include "curb/core/flat_orderbook.hpp"
#include "curb/core/fraksi.hpp"
#include "curb/core/symbol_registry.hpp"
#include "curb/core/types.hpp"
#include "curb/fee/fee_model.hpp"
#include "curb/feed/binary_mmap_feed.hpp"
#include "curb/sim/fast_fifo_queue.hpp"
#include "curb/sim/stochastic_gateway.hpp"
#include "curb/strategy/parameterized_strategy.hpp"

namespace curb {

struct TensorEngineConfig {
    double initial_cash{100'000'000.0};
    double tick_value{1.0};
    int32_t min_tick{0};
    int32_t max_tick{0}; // 0/0 triggers automatic slice tick-range scan in prepare()
    GatewayMode gateway_mode{GatewayMode::ZeroLatency};
    uint64_t gateway_seed{42};
    int32_t gateway_distance_km{0};
    SweepPolicy sweep_policy{SweepPolicy::Optimistic};
    InstrumentSpec default_spec{InstrumentSpec::idx_equity("IDX", 0.0, 0.0, 0.0, 0)};
    bool use_idx_tick_rule{true};
    double buy_fee_rate{0.001515};
    double sell_fee_rate{0.002515};
    double min_ticket_fee{5000.0};
    double periods_per_year{252.0};
    double risk_free_rate{0.0};
    bool record_equity_curve{true};
};

struct TensorEngineResult {
    std::vector<Timestamp> timestamps;
    std::vector<double> equity_curve;
    std::vector<double> balance_curve;
    std::vector<TradeRecord> trades;
    PerformanceMetrics metrics{};
    uint64_t events_processed{0};
    uint64_t total_fills{0};
};

struct WfoFoldResult {
    size_t fold_id{0};
    size_t train_start{0};
    size_t train_end{0};
    size_t test_start{0};
    size_t test_end{0};
    size_t best_config_index{0};
    PerformanceMetrics is_metrics{};
    PerformanceMetrics oos_metrics{};
};

// zero-allocation hot-path replay engine wiring BinaryMmapFeed -> FlatOrderBook -> FastFifoQueueMatcher -> StochasticGateway
class TensorEngine {
private:
    struct InFlightCmd {
        int64_t arrival_time_ns{0};
        uint64_t seq_no{0};
        bool is_cancel{false};
        OrderId order_id{0};
        uint16_t symbol_id{0};
        Side side{Side::Buy};
        OrderType order_type{OrderType::Limit};
        Price price{0.0};
        Quantity quantity{0};
        bool active{false};
    };

    struct OrderMeta {
        OrderId order_id{0};
        uint16_t symbol_id{0};
        Side side{Side::Buy};
        double locked_cash{0.0};
        Quantity locked_qty{0};
        Quantity remaining_qty{0};
        double filled_notional{0.0};
        bool active{false};
    };

    struct TensorTrade {
        uint16_t symbol_id{0};
        Side side{Side::Buy};
        Price entry_price{0.0};
        Price exit_price{0.0};
        double size{0.0};
        double pnl{0.0};
        double mfe{0.0};
        double mae{0.0};
        double holding_seconds{0.0};
        ExitReason exit_reason{ExitReason::Signal};
        double multiplier{1.0};
    };

    struct SymbolState {
        FlatOrderBook book;
        Quantity pos_qty{0};
        Quantity locked_sell_qty{0};
        Price avg_entry_price{0.0};
        Price last_mark_price{0.0};
        double realized_pnl{0.0};
        double total_fees{0.0};

        // excursion tracking
        bool exc_open{false};
        Side exc_side{Side::Buy};
        Price exc_entry_price{0.0};
        Quantity exc_open_qty{0};
        double exc_open_entry_fee{0.0};
        Timestamp exc_entry_time_ns{0};
        double max_favorable_pnl{0.0};
        double max_adverse_pnl{0.0};

        // strategy lifecycle state
        bool in_position{false};
        bool is_short{false};
        Price strat_entry_price{0.0};
        Quantity strat_open_qty{0};
        Quantity strat_original_qty{0};
        bool breakeven_active{false};
        Price effective_stop{0.0};
        bool tp1_executed{false};
        OrderId active_entry_order{0};
        OrderId active_exit_order{0};
        Quantity active_exit_remaining{0};
        ExitReason pending_exit_reason{ExitReason::Signal};
        int holding_bars{0};

        // microstructure state
        double rolling_ofi{0.0};
        double rolling_buy_vol{0.0};
        double rolling_sell_vol{0.0};

        void reset_runtime() noexcept {
            book.clear();
            pos_qty = 0;
            locked_sell_qty = 0;
            avg_entry_price = 0.0;
            last_mark_price = 0.0;
            realized_pnl = 0.0;
            total_fees = 0.0;
            exc_open = false;
            exc_side = Side::Buy;
            exc_entry_price = 0.0;
            exc_open_qty = 0;
            exc_open_entry_fee = 0.0;
            exc_entry_time_ns = 0;
            max_favorable_pnl = 0.0;
            max_adverse_pnl = 0.0;
            in_position = false;
            is_short = false;
            strat_entry_price = 0.0;
            strat_open_qty = 0;
            strat_original_qty = 0;
            breakeven_active = false;
            effective_stop = 0.0;
            tp1_executed = false;
            active_entry_order = 0;
            active_exit_order = 0;
            active_exit_remaining = 0;
            pending_exit_reason = ExitReason::Signal;
            holding_bars = 0;
            rolling_ofi = 0.0;
            rolling_buy_vol = 0.0;
            rolling_sell_vol = 0.0;
        }

        [[nodiscard]] double vpin() const noexcept {
            double total = rolling_buy_vol + rolling_sell_vol;
            if (total <= 0.0) return 0.0;
            return std::clamp(std::abs(rolling_buy_vol - rolling_sell_vol) / total, 0.0, 1.0);
        }
    };

    static constexpr size_t kMaxPendingCmds = 256;

    TensorEngineConfig cfg_;
    IdxEquityFeeModel fee_model_;
    IdxFraksi idx_tick_rule_;
    FixedTickRule fixed_tick_rule_;
    FastFifoQueueMatcher matcher_;
    StochasticGateway gateway_;

    double cash_{0.0};
    double locked_cash_{0.0};
    OrderId next_order_id_{1};
    uint64_t seq_counter_{0};
    uint64_t events_processed_{0};
    uint64_t total_fills_{0};
    bool prepared_{false};
    int32_t resolved_min_tick_{1};
    int32_t resolved_max_tick_{10000};

    std::vector<SymbolState> symbol_states_;
    std::array<InFlightCmd, kMaxPendingCmds> pending_cmds_{};
    size_t pending_count_{0};
    std::array<OrderMeta, FastFifoQueueMatcher::MAX_ACTIVE_ORDERS> order_metas_{};
    std::array<Fill, FastFifoQueueMatcher::MAX_ACTIVE_ORDERS> fill_buf_{};

    std::vector<Timestamp> timestamps_;
    std::vector<double> equity_curve_;
    std::vector<double> balance_curve_;
    std::vector<TensorTrade> compact_trades_;

    [[nodiscard]] Price tick_to_price(int32_t tick) const noexcept {
        return static_cast<double>(tick) * cfg_.tick_value;
    }

    [[nodiscard]] int32_t price_to_tick(Price px) const noexcept {
        if (cfg_.tick_value <= 0.0) return 0;
        return static_cast<int32_t>(std::llround(px / cfg_.tick_value));
    }

    [[nodiscard]] const ITickRule* active_tick_rule() const noexcept {
        if (cfg_.use_idx_tick_rule) return &idx_tick_rule_;
        return &fixed_tick_rule_;
    }

    [[nodiscard]] Price snap_price(Price px, Side side) const noexcept {
        if (px <= 0.0) return 0.0;
        const ITickRule* rule = active_tick_rule();
        if (!rule) return px;
        RoundMode mode = (side == Side::Buy) ? RoundMode::Floor : RoundMode::Ceil;
        Price snapped = rule->snap(px, mode);
        if (snapped <= 0.0) snapped = rule->snap(px, RoundMode::Nearest);
        return (snapped > 0.0) ? snapped : px;
    }

    [[nodiscard]] double available_cash() const noexcept {
        return std::max(0.0, cash_ - locked_cash_);
    }

    [[nodiscard]] double total_equity() const noexcept {
        double eq = cash_;
        for (const auto& st : symbol_states_) {
            if (st.pos_qty != 0 && st.last_mark_price > 0.0) {
                eq += st.last_mark_price * cfg_.default_spec.from_qty(st.pos_qty) * cfg_.default_spec.multiplier;
            }
        }
        return eq;
    }

    [[nodiscard]] double realized_balance() const noexcept {
        double realized = 0.0;
        double fees = 0.0;
        for (const auto& st : symbol_states_) {
            realized += st.realized_pnl;
            fees += st.total_fees;
        }
        return cfg_.initial_cash + realized - fees;
    }

    OrderMeta* find_order_meta(OrderId oid) noexcept {
        for (auto& m : order_metas_) {
            if (m.active && m.order_id == oid) return &m;
        }
        return nullptr;
    }

    OrderMeta* allocate_order_meta() noexcept {
        for (auto& m : order_metas_) {
            if (!m.active) return &m;
        }
        return nullptr;
    }

    void release_order_meta(OrderId oid) noexcept {
        OrderMeta* m = find_order_meta(oid);
        if (!m) return;
        if (m->locked_cash > 0.0) {
            locked_cash_ = std::max(0.0, locked_cash_ - m->locked_cash);
        }
        if (m->locked_qty > 0 && m->symbol_id < symbol_states_.size()) {
            auto& st = symbol_states_[m->symbol_id];
            st.locked_sell_qty = std::max<Quantity>(0, st.locked_sell_qty - m->locked_qty);
        }
        *m = OrderMeta{};
    }

    static void clear_active_order_refs(SymbolState& st, OrderId oid) noexcept {
        if (st.active_entry_order == oid) st.active_entry_order = 0;
        if (st.active_exit_order == oid) {
            st.active_exit_order = 0;
            st.active_exit_remaining = 0;
        }
    }

    bool submit_order(uint16_t symbol_id,
                      Side side,
                      OrderType order_type,
                      Price price,
                      Quantity qty,
                      Timestamp now_ns,
                      bool allow_short,
                      OrderId& out_order_id) noexcept {
        if (qty <= 0 || !std::isfinite(price) || price <= 0.0 || symbol_id >= symbol_states_.size()) return false;
        const InstrumentSpec& spec = cfg_.default_spec;
        if (!spec.is_valid_lot(qty)) return false;
        if (order_type == OrderType::Limit) {
            if (!spec.limits.is_within_bounds(price)) return false;
            const ITickRule* rule = active_tick_rule();
            if (rule && !rule->is_valid(price)) return false;
        }
        if (pending_count_ >= kMaxPendingCmds) return false;

        OrderMeta* meta = allocate_order_meta();
        if (!meta) return false;

        auto& st = symbol_states_[symbol_id];
        OrderId oid = next_order_id_++;
        Fill est_fill{side, price, qty, order_type == OrderType::Limit, oid, "", now_ns,
                      0.0, spec.multiplier, spec.qty_scale()};
        double est_fee = fee_model_.calculate_fee(est_fill);

        if (side == Side::Buy) {
            double req_cash = spec.notional(price, qty) + est_fee;
            if (req_cash > available_cash()) return false;
            locked_cash_ += req_cash;
            *meta = OrderMeta{oid, symbol_id, side, req_cash, 0, qty, 0.0, true};
        } else {
            Quantity avail_shares = std::max<Quantity>(0, st.pos_qty - st.locked_sell_qty);
            if (!allow_short && avail_shares < qty) return false;
            Quantity lock_q = std::min(qty, avail_shares);
            st.locked_sell_qty += lock_q;
            *meta = OrderMeta{oid, symbol_id, side, 0.0, lock_q, qty, 0.0, true};
        }

        int64_t lat = gateway_.sample_total_latency_ns(cfg_.gateway_distance_km);
        pending_cmds_[pending_count_++] = InFlightCmd{
            now_ns + lat, seq_counter_++, false, oid, symbol_id, side, order_type, price, qty, true
        };
        out_order_id = oid;
        return true;
    }

    static void update_excursion(SymbolState& st, Price mark_px, const InstrumentSpec& spec) noexcept {
        if (!st.exc_open || st.exc_open_qty <= 0 || mark_px <= 0.0) return;
        double diff = (st.exc_side == Side::Buy)
            ? (mark_px - st.exc_entry_price)
            : (st.exc_entry_price - mark_px);
        double open_pnl = diff * spec.from_qty(st.exc_open_qty) * spec.multiplier;
        if (open_pnl > st.max_favorable_pnl) st.max_favorable_pnl = open_pnl;
        if (open_pnl < st.max_adverse_pnl) st.max_adverse_pnl = open_pnl;
    }

    void record_fill(uint16_t symbol_id,
                     Side side,
                     Price price,
                     Quantity qty,
                     bool is_maker,
                     OrderId order_id,
                     Timestamp ts_ns,
                     const ParameterizedStrategyConfig& strat_cfg) noexcept {
        if (qty <= 0 || symbol_id >= symbol_states_.size()) return;
        ++total_fills_;

        SymbolState& st = symbol_states_[symbol_id];
        const InstrumentSpec& spec = cfg_.default_spec;
        OrderMeta* meta = find_order_meta(order_id);
        double prior_notional = meta ? meta->filled_notional : 0.0;
        Fill tmp{side, price, qty, is_maker, order_id, "", ts_ns,
                 0.0, spec.multiplier, spec.qty_scale()};
        double fee = fee_model_.calculate_incremental_fee(tmp, prior_notional);
        double notional = spec.notional(price, qty);

        if (meta) {
            meta->filled_notional += tmp.notional();
            if (side == Side::Buy && meta->remaining_qty > 0) {
                double rel = meta->locked_cash;
                if (qty < meta->remaining_qty) {
                    rel = meta->locked_cash * (static_cast<double>(qty) / static_cast<double>(meta->remaining_qty));
                }
                locked_cash_ = std::max(0.0, locked_cash_ - rel);
                meta->locked_cash = std::max(0.0, meta->locked_cash - rel);
            } else if (side == Side::Sell && meta->locked_qty > 0) {
                Quantity rel_q = std::min(meta->locked_qty, qty);
                st.locked_sell_qty = std::max<Quantity>(0, st.locked_sell_qty - rel_q);
                meta->locked_qty -= rel_q;
            }
            meta->remaining_qty = std::max<Quantity>(0, meta->remaining_qty - qty);
            if (meta->remaining_qty == 0) {
                if (meta->locked_cash > 0.0) {
                    locked_cash_ = std::max(0.0, locked_cash_ - meta->locked_cash);
                }
                *meta = OrderMeta{};
            }
        }

        // portfolio cash & position update
        st.last_mark_price = price;
        st.total_fees += fee;
        if (side == Side::Buy) {
            cash_ -= (notional + fee);
            if (st.pos_qty >= 0) {
                double old_u = spec.from_qty(st.pos_qty);
                double add_u = spec.from_qty(qty);
                st.avg_entry_price = (st.avg_entry_price * old_u + price * add_u) / (old_u + add_u);
                st.pos_qty += qty;
            } else {
                Quantity closed = std::min<Quantity>(-st.pos_qty, qty);
                st.realized_pnl += (st.avg_entry_price - price) * spec.from_qty(closed) * spec.multiplier;
                st.pos_qty += qty;
                if (st.pos_qty == 0) st.avg_entry_price = 0.0;
                else if (st.pos_qty > 0) st.avg_entry_price = price;
            }
        } else {
            cash_ += (notional - fee);
            if (st.pos_qty > 0) {
                Quantity closed = std::min<Quantity>(st.pos_qty, qty);
                st.realized_pnl += (price - st.avg_entry_price) * spec.from_qty(closed) * spec.multiplier;
                st.pos_qty -= qty;
                if (st.pos_qty == 0) st.avg_entry_price = 0.0;
                else if (st.pos_qty < 0) st.avg_entry_price = price;
            } else {
                double old_u = spec.from_qty(-st.pos_qty);
                double add_u = spec.from_qty(qty);
                st.avg_entry_price = (st.avg_entry_price * old_u + price * add_u) / (old_u + add_u);
                st.pos_qty -= qty;
            }
        }

        // excursion & round-trip trade attribution (with flip preservation)
        if (!st.exc_open) {
            st.exc_open = true;
            st.exc_side = side;
            st.exc_entry_price = price;
            st.exc_open_qty = qty;
            st.exc_open_entry_fee = fee;
            st.exc_entry_time_ns = ts_ns;
            st.max_favorable_pnl = 0.0;
            st.max_adverse_pnl = 0.0;
        } else if (st.exc_side == side) {
            double old_q = static_cast<double>(st.exc_open_qty);
            double add_q = static_cast<double>(qty);
            st.exc_entry_price = (st.exc_entry_price * old_q + price * add_q) / (old_q + add_q);
            st.exc_open_qty += qty;
            st.exc_open_entry_fee += fee;
        } else {
            Quantity closed = std::min<Quantity>(st.exc_open_qty, qty);
            update_excursion(st, price, spec);
            double gross = ((st.exc_side == Side::Buy) ? (price - st.exc_entry_price) : (st.exc_entry_price - price)) *
                           spec.from_qty(closed) * spec.multiplier;
            double entry_fee_share = (st.exc_open_qty > 0)
                ? st.exc_open_entry_fee * (static_cast<double>(closed) / static_cast<double>(st.exc_open_qty))
                : 0.0;
            double exit_fee_share = (qty > 0)
                ? fee * (static_cast<double>(closed) / static_cast<double>(qty))
                : 0.0;
            double net = gross - entry_fee_share - exit_fee_share;
            double hold_s = (ts_ns > st.exc_entry_time_ns)
                ? (static_cast<double>(ts_ns - st.exc_entry_time_ns) / 1e9)
                : 0.0;
            if (compact_trades_.size() < compact_trades_.capacity()) {
                compact_trades_.push_back(TensorTrade{
                    symbol_id, st.exc_side, st.exc_entry_price, price,
                    spec.from_qty(closed), net, st.max_favorable_pnl, st.max_adverse_pnl,
                    hold_s, st.pending_exit_reason, spec.multiplier
                });
            }
            st.exc_open_qty -= closed;
            st.exc_open_entry_fee = std::max(0.0, st.exc_open_entry_fee - entry_fee_share);
            Quantity flip_rem = qty - closed;
            if (flip_rem > 0) {
                st.exc_side = side;
                st.exc_entry_price = price;
                st.exc_open_qty = flip_rem;
                st.exc_open_entry_fee = std::max(0.0, fee - exit_fee_share);
                st.exc_entry_time_ns = ts_ns;
                st.max_favorable_pnl = 0.0;
                st.max_adverse_pnl = 0.0;
            } else if (st.exc_open_qty == 0) {
                st.exc_open = false;
            }
        }

        // strategy tracker sync
        if (order_id == st.active_entry_order && (!meta || !meta->active)) {
            st.active_entry_order = 0;
        }
        if (order_id == st.active_exit_order) {
            st.active_exit_remaining = (qty >= st.active_exit_remaining) ? 0 : (st.active_exit_remaining - qty);
            if (st.active_exit_remaining == 0 || !meta || !meta->active) {
                st.active_exit_order = 0;
            }
        }
        if (!st.in_position) {
            st.in_position = true;
            st.is_short = (side == Side::Sell);
            st.strat_entry_price = price;
            st.strat_open_qty = qty;
            st.strat_original_qty = qty;
            st.breakeven_active = false;
            st.tp1_executed = false;
            st.holding_bars = 0;
            st.effective_stop = st.is_short
                ? price * (1.0 + strat_cfg.stop_loss)
                : price * (1.0 - strat_cfg.stop_loss);
        } else if (st.is_short == (side == Side::Sell)) {
            double old_q = static_cast<double>(st.strat_open_qty);
            double add_q = static_cast<double>(qty);
            st.strat_entry_price = (st.strat_entry_price * old_q + price * add_q) / (old_q + add_q);
            st.strat_open_qty += qty;
            st.strat_original_qty += qty;
        } else {
            if (qty >= st.strat_open_qty) {
                Quantity flip_rem = qty - st.strat_open_qty;
                if (flip_rem > 0) {
                    st.is_short = (side == Side::Sell);
                    st.strat_entry_price = price;
                    st.strat_open_qty = flip_rem;
                    st.strat_original_qty = flip_rem;
                    st.breakeven_active = false;
                    st.tp1_executed = false;
                    st.holding_bars = 0;
                    st.effective_stop = st.is_short
                        ? price * (1.0 + strat_cfg.stop_loss)
                        : price * (1.0 - strat_cfg.stop_loss);
                } else {
                    st.strat_open_qty = 0;
                    st.in_position = false;
                    st.breakeven_active = false;
                    st.active_exit_order = 0;
                    st.active_exit_remaining = 0;
                    st.pending_exit_reason = ExitReason::Signal;
                }
            } else {
                st.strat_open_qty -= qty;
            }
        }
    }

    void execute_arrived_command(const InFlightCmd& cmd, const ParameterizedStrategyConfig& strat_cfg) noexcept {
        if (cmd.is_cancel) {
            if (matcher_.cancel_order(cmd.order_id)) {
                if (cmd.symbol_id < symbol_states_.size()) {
                    clear_active_order_refs(symbol_states_[cmd.symbol_id], cmd.order_id);
                }
                release_order_meta(cmd.order_id);
            }
            return;
        }

        if (cmd.symbol_id >= symbol_states_.size()) {
            release_order_meta(cmd.order_id);
            return;
        }
        SymbolState& st = symbol_states_[cmd.symbol_id];
        // release active order slot refs on any delayed rejection so the symbol cannot wedge
        if (cmd.quantity <= 0 ||
            (cmd.order_type == OrderType::Limit && (!std::isfinite(cmd.price) || cmd.price <= 0.0))) {
            clear_active_order_refs(st, cmd.order_id);
            release_order_meta(cmd.order_id);
            return;
        }
        if (cmd.order_type == OrderType::Limit && !cfg_.default_spec.limits.is_within_bounds(cmd.price)) {
            clear_active_order_refs(st, cmd.order_id);
            release_order_meta(cmd.order_id);
            return;
        }
        const ITickRule* rule = active_tick_rule();
        if (rule && cmd.order_type == OrderType::Limit && !rule->is_valid(cmd.price)) {
            clear_active_order_refs(st, cmd.order_id);
            release_order_meta(cmd.order_id);
            return;
        }

        int32_t limit_tick = price_to_tick(cmd.price);
        Quantity remaining = cmd.quantity;

        // marketable limit or market order walks opposite levels of FlatOrderBook
        if (cmd.side == Side::Buy) {
            while (remaining > 0 && st.book.has_ask()) {
                int32_t ask_tick = st.book.best_ask_tick();
                if (cmd.order_type == OrderType::Limit && ask_tick > limit_tick) break;
                uint32_t avail = st.book.best_ask_volume();
                if (avail == 0) {
                    st.book.clear_level(CompactSide::Sell, ask_tick);
                    continue;
                }
                Quantity fill_qty = std::min<Quantity>(remaining, static_cast<Quantity>(avail));
                Price fill_px = tick_to_price(ask_tick);
                int32_t dec = -static_cast<int32_t>(std::min<Quantity>(fill_qty, std::numeric_limits<int32_t>::max()));
                st.book.apply_delta(CompactSide::Sell, ask_tick, dec, 0);
                record_fill(cmd.symbol_id, Side::Buy, fill_px, fill_qty, false, cmd.order_id, cmd.arrival_time_ns, strat_cfg);
                remaining -= fill_qty;
            }
        } else {
            while (remaining > 0 && st.book.has_bid()) {
                int32_t bid_tick = st.book.best_bid_tick();
                if (cmd.order_type == OrderType::Limit && bid_tick < limit_tick) break;
                uint32_t avail = st.book.best_bid_volume();
                if (avail == 0) {
                    st.book.clear_level(CompactSide::Buy, bid_tick);
                    continue;
                }
                Quantity fill_qty = std::min<Quantity>(remaining, static_cast<Quantity>(avail));
                Price fill_px = tick_to_price(bid_tick);
                int32_t dec = -static_cast<int32_t>(std::min<Quantity>(fill_qty, std::numeric_limits<int32_t>::max()));
                st.book.apply_delta(CompactSide::Buy, bid_tick, dec, 0);
                record_fill(cmd.symbol_id, Side::Sell, fill_px, fill_qty, false, cmd.order_id, cmd.arrival_time_ns, strat_cfg);
                remaining -= fill_qty;
            }
        }

        if (remaining > 0 && cmd.order_type == OrderType::Limit) {
            OrderRequest req{};
            req.order_id = cmd.order_id;
            req.symbol_id = cmd.symbol_id;
            req.side = cmd.side;
            req.order_type = cmd.order_type;
            req.price = cmd.price;
            req.quantity = remaining;
            req.timestamp_ns = cmd.arrival_time_ns;
            req.explicit_queue_ahead = static_cast<Quantity>(
                st.book.volume_at_tick(to_compact_side(cmd.side), limit_tick));
            if (matcher_.submit_order(req) != RejectReason::None) {
                clear_active_order_refs(st, cmd.order_id);
                release_order_meta(cmd.order_id);
            }
        } else if (remaining > 0) {
            clear_active_order_refs(st, cmd.order_id);
            release_order_meta(cmd.order_id);
        }
    }

    void flush_gateway(Timestamp up_to_ns, const ParameterizedStrategyConfig& strat_cfg) noexcept {
        while (pending_count_ > 0) {
            size_t best_idx = kMaxPendingCmds;
            for (size_t i = 0; i < pending_count_; ++i) {
                const auto& c = pending_cmds_[i];
                if (c.arrival_time_ns <= up_to_ns) {
                    if (best_idx == kMaxPendingCmds ||
                        c.arrival_time_ns < pending_cmds_[best_idx].arrival_time_ns ||
                        (c.arrival_time_ns == pending_cmds_[best_idx].arrival_time_ns &&
                         c.seq_no < pending_cmds_[best_idx].seq_no)) {
                        best_idx = i;
                    }
                }
            }
            if (best_idx == kMaxPendingCmds) break;
            InFlightCmd cmd = pending_cmds_[best_idx];
            pending_cmds_[best_idx] = pending_cmds_[pending_count_ - 1];
            --pending_count_;
            execute_arrived_command(cmd, strat_cfg);
        }
    }

    void evaluate_strategy_on_trade(const CompactMarketEvent& ev,
                                    SymbolState& st,
                                    Price trade_px,
                                    const ParameterizedStrategyConfig& strat_cfg) noexcept {
        if (trade_px <= 0.0) return;

        if (st.in_position) {
            ++st.holding_bars;
            double ret_pct = st.is_short
                ? ((st.strat_entry_price - trade_px) / st.strat_entry_price)
                : ((trade_px - st.strat_entry_price) / st.strat_entry_price);

            if (!st.breakeven_active && ret_pct >= strat_cfg.breakeven_trigger) {
                st.breakeven_active = true;
                st.effective_stop = st.is_short
                    ? st.strat_entry_price * (1.0 - strat_cfg.breakeven_offset)
                    : st.strat_entry_price * (1.0 + strat_cfg.breakeven_offset);
            }

            if (st.active_exit_order != 0) {
                return;
            }

            bool stop_hit = (ret_pct <= -strat_cfg.stop_loss) ||
                (st.breakeven_active && (st.is_short ? (trade_px >= st.effective_stop)
                                                     : (trade_px <= st.effective_stop)));

            Quantity exit_qty = 0;
            ExitReason exit_reason = ExitReason::Signal;
            if (stop_hit) {
                exit_qty = st.strat_open_qty;
                exit_reason = st.breakeven_active ? ExitReason::TrailingStop : ExitReason::StopLoss;
            } else if (ret_pct >= strat_cfg.take_profit_2) {
                exit_qty = st.strat_open_qty;
                exit_reason = ExitReason::TakeProfit;
            } else if (!st.tp1_executed && ret_pct >= strat_cfg.take_profit_1) {
                Quantity lot = std::max<Quantity>(1, cfg_.default_spec.lot_size);
                Quantity half_lot = ((st.strat_original_qty / 2) / lot) * lot;
                if (half_lot > 0 && half_lot <= st.strat_open_qty) {
                    st.tp1_executed = true;
                    exit_qty = half_lot;
                    exit_reason = ExitReason::TakeProfit;
                }
            } else if (st.holding_bars >= strat_cfg.max_holding_bars) {
                exit_qty = st.strat_open_qty;
                exit_reason = ExitReason::TimeExpired;
            }

            if (exit_qty > 0) {
                Side exit_side = st.is_short ? Side::Buy : Side::Sell;
                Price exit_px = snap_price(trade_px, exit_side);
                OrderId oid = 0;
                if (submit_order(ev.symbol_id, exit_side, OrderType::Limit, exit_px,
                                 exit_qty, ev.timestamp_ns, strat_cfg.allow_short, oid)) {
                    st.active_exit_order = oid;
                    st.active_exit_remaining = exit_qty;
                    st.pending_exit_reason = exit_reason;
                }
            }
            return;
        }

        if (st.active_entry_order != 0) return;

        uint32_t bid_vol = st.book.best_bid_volume();
        uint32_t ask_vol = st.book.best_ask_volume();
        if (bid_vol == 0 && ask_vol == 0) {
            bid_vol = static_cast<uint32_t>(std::min<double>(st.rolling_buy_vol, 1e9));
            ask_vol = static_cast<uint32_t>(std::min<double>(st.rolling_sell_vol, 1e9));
        }
        double signal = ParameterizedStrategy::compute_shark_score(bid_vol, ask_vol, st.rolling_ofi, 0.0);

        Side entry_side = Side::Buy;
        bool want_entry = false;
        if (signal >= strat_cfg.shark_score_entry_long) {
            entry_side = Side::Buy;
            want_entry = true;
        } else if (strat_cfg.allow_short && signal <= strat_cfg.shark_score_entry_short) {
            entry_side = Side::Sell;
            want_entry = true;
        }
        if (!want_entry) return;

        Quantity qty = strat_cfg.fixed_order_quantity;
        Price bb = st.book.has_bid() ? tick_to_price(st.book.best_bid_tick()) : trade_px;
        Price ba = st.book.has_ask() ? tick_to_price(st.book.best_ask_tick()) : trade_px;
        if (ba < bb) ba = bb;

        Price order_px = (entry_side == Side::Buy) ? bb : ba;
        if (strat_cfg.use_ev_router && bb > 0.0 && ba >= bb) {
            Quantity q_ahead = (entry_side == Side::Buy) ? bid_vol : ask_vol;
            double denom = static_cast<double>(q_ahead + qty);
            double fill_prob = (denom > 0.0) ? std::clamp(static_cast<double>(ev.quantity) / denom, 0.05, 0.95) : 0.85;
            double expected_alpha = std::abs(signal) * 0.01;
            double side_fee = (entry_side == Side::Buy) ? cfg_.buy_fee_rate : cfg_.sell_fee_rate;
            auto action = ParameterizedStrategy::route_expected_value(
                entry_side, bb, ba, fill_prob, expected_alpha, true,
                side_fee, side_fee);
            if (action == ExecutionAction::Hold) return;
            if (action == ExecutionAction::AggressiveSweep) {
                order_px = (entry_side == Side::Buy) ? ba : bb;
            }
        }

        order_px = snap_price(order_px, entry_side);
        OrderId oid = 0;
        if (submit_order(ev.symbol_id, entry_side, OrderType::Limit, order_px,
                         qty, ev.timestamp_ns, strat_cfg.allow_short, oid)) {
            st.active_entry_order = oid;
        }
    }

public:
    explicit TensorEngine(TensorEngineConfig cfg = {})
        : cfg_(std::move(cfg)),
          fee_model_(cfg_.buy_fee_rate, cfg_.sell_fee_rate, cfg_.min_ticket_fee),
          fixed_tick_rule_(cfg_.tick_value > 0.0 ? cfg_.tick_value : 1.0),
          matcher_(cfg_.sweep_policy),
          gateway_(cfg_.gateway_mode, cfg_.gateway_seed) {}

    [[nodiscard]] const TensorEngineConfig& config() const noexcept { return cfg_; }
    void set_default_limits(const InstrumentLimits& limits) noexcept { cfg_.default_spec.limits = limits; }

    // pre-scans slice bounds and pre-allocates all buffers so replay_prepared() makes zero heap allocs
    void prepare(const BinaryMmapFeed& feed, size_t start_idx, size_t end_idx) {
        size_t total = feed.total_events();
        if (start_idx > end_idx || end_idx > total) {
            throw std::out_of_range("TensorEngine: slice range out of bounds");
        }

        int32_t min_t = std::numeric_limits<int32_t>::max();
        int32_t max_t = std::numeric_limits<int32_t>::min();
        uint16_t max_sym = 0;
        size_t trade_count = 0;

        CompactMarketEvent ev{};
        for (size_t i = start_idx; i < end_idx; ++i) {
            if (!feed.read_at(i, ev)) break;
            if (ev.symbol_id > max_sym) max_sym = ev.symbol_id;
            if (ev.price_ticks < min_t) min_t = ev.price_ticks;
            if (ev.price_ticks > max_t) max_t = ev.price_ticks;
            auto act = to_mbo_action(ev.action);
            if (act == MboAction::Trade || act == MboAction::Execute) {
                ++trade_count;
            }
        }

        if (cfg_.min_tick != 0 || cfg_.max_tick != 0) {
            resolved_min_tick_ = std::min(cfg_.min_tick, cfg_.max_tick);
            resolved_max_tick_ = std::max(cfg_.min_tick, cfg_.max_tick);
        } else if (min_t <= max_t) {
            int64_t lo = static_cast<int64_t>(min_t) - 64;
            int64_t hi = static_cast<int64_t>(max_t) + 64;
            if (hi - lo + 1 > FlatOrderBook::kMaxTickSpan) {
                lo = min_t;
                hi = max_t;
            }
            resolved_min_tick_ = static_cast<int32_t>(std::max<int64_t>(lo, std::numeric_limits<int32_t>::min() + 1));
            resolved_max_tick_ = static_cast<int32_t>(std::min<int64_t>(hi, std::numeric_limits<int32_t>::max() - 1));
        } else {
            resolved_min_tick_ = 0;
            resolved_max_tick_ = 10000;
        }

        symbol_states_.resize(static_cast<size_t>(max_sym) + 1);
        for (auto& st : symbol_states_) {
            if (!st.book.is_initialized() ||
                st.book.min_tick() != resolved_min_tick_ ||
                st.book.max_tick() != resolved_max_tick_) {
                st.book.init_bounds(resolved_min_tick_, resolved_max_tick_);
            }
            st.reset_runtime();
        }

        matcher_.clear();
        matcher_.set_sweep_policy(cfg_.sweep_policy);
        gateway_.set_mode(cfg_.gateway_mode);
        gateway_.set_seed(cfg_.gateway_seed);

        cash_ = cfg_.initial_cash;
        locked_cash_ = 0.0;
        next_order_id_ = 1;
        seq_counter_ = 0;
        events_processed_ = 0;
        total_fills_ = 0;
        pending_count_ = 0;
        for (auto& m : order_metas_) m = OrderMeta{};

        timestamps_.clear();
        equity_curve_.clear();
        balance_curve_.clear();
        if (cfg_.record_equity_curve && trade_count > 0) {
            timestamps_.reserve(trade_count);
            equity_curve_.reserve(trade_count);
            balance_curve_.reserve(trade_count);
        }
        compact_trades_.clear();
        compact_trades_.reserve(std::max<size_t>(1024, trade_count));
        prepared_ = true;
    }

    // strictly zero-allocation hot replay over pre-allocated buffers
    void replay_prepared(const BinaryMmapFeed& feed,
                         size_t start_idx,
                         size_t end_idx,
                         const ParameterizedStrategyConfig& strat_cfg) noexcept {
        if (!prepared_) return;
        CompactMarketEvent ev{};
        const InstrumentSpec& spec = cfg_.default_spec;

        for (size_t i = start_idx; i < end_idx; ++i) {
            if (!feed.read_at(i, ev)) break;
            if (ev.symbol_id >= symbol_states_.size()) continue;
            if (ev.board != static_cast<uint8_t>(CompactBoard::Regular)) continue;

            flush_gateway(ev.timestamp_ns, strat_cfg);

            SymbolState& st = symbol_states_[ev.symbol_id];
            Side side = to_side(ev.side);
            CompactSide cside = to_compact_side(side);
            MboAction act = to_mbo_action(ev.action);
            ++events_processed_;

            switch (act) {
                case MboAction::Reset:
                    st.book.clear();
                    break;
                case MboAction::Add:
                    if (ev.quantity > 0) {
                        int32_t qty_i = static_cast<int32_t>(
                            std::min<uint32_t>(ev.quantity, static_cast<uint32_t>(std::numeric_limits<int32_t>::max())));
                        st.book.apply_delta(cside, ev.price_ticks, qty_i, 1);
                    }
                    break;
                case MboAction::Modify:
                    st.book.set_level(cside, ev.price_ticks, ev.quantity, ev.quantity > 0 ? 1U : 0U);
                    break;
                case MboAction::Cancel: {
                    uint32_t pre_qty = st.book.volume_at_tick(cside, ev.price_ticks);
                    int32_t qty_i = static_cast<int32_t>(
                        std::min<uint32_t>(ev.quantity, static_cast<uint32_t>(std::numeric_limits<int32_t>::max())));
                    st.book.apply_delta(cside, ev.price_ticks, -qty_i, -1);
                    Price px = tick_to_price(ev.price_ticks);
                    matcher_.on_level_cancel(
                        ev.symbol_id, side, px, static_cast<Quantity>(ev.quantity),
                        static_cast<Quantity>(std::max<uint32_t>(pre_qty, ev.quantity)), st.vpin());
                    break;
                }
                case MboAction::Trade:
                case MboAction::Execute: {
                    Price trade_px = tick_to_price(ev.price_ticks);
                    if (ev.quantity > 0 && trade_px > 0.0) {
                        double qd = static_cast<double>(ev.quantity);
                        st.rolling_ofi = 0.90 * st.rolling_ofi + ((side == Side::Buy) ? qd : -qd);
                        if (side == Side::Buy) {
                            st.rolling_buy_vol = 0.90 * st.rolling_buy_vol + qd;
                            st.rolling_sell_vol *= 0.90;
                        } else {
                            st.rolling_sell_vol = 0.90 * st.rolling_sell_vol + qd;
                            st.rolling_buy_vol *= 0.90;
                        }

                        size_t nf = matcher_.on_market_trade(
                            ev.symbol_id, trade_px, static_cast<Quantity>(ev.quantity), ev.timestamp_ns, fill_buf_);
                        for (size_t f = 0; f < nf; ++f) {
                            record_fill(ev.symbol_id, fill_buf_[f].side, fill_buf_[f].price,
                                        fill_buf_[f].quantity, fill_buf_[f].is_maker,
                                        fill_buf_[f].order_id, fill_buf_[f].timestamp_ns, strat_cfg);
                        }

                        st.last_mark_price = trade_px;
                        update_excursion(st, trade_px, spec);
                        evaluate_strategy_on_trade(ev, st, trade_px, strat_cfg);

                        if (cfg_.record_equity_curve && timestamps_.size() < timestamps_.capacity()) {
                            timestamps_.push_back(ev.timestamp_ns);
                            equity_curve_.push_back(total_equity());
                            balance_curve_.push_back(realized_balance());
                        }
                    }
                    break;
                }
                default:
                    break;
            }

            flush_gateway(ev.timestamp_ns, strat_cfg);
        }
    }

    TensorEngineResult finalize_result(const SymbolRegistry* registry = nullptr) {
        TensorEngineResult res{};
        res.timestamps = timestamps_;
        res.equity_curve = equity_curve_;
        res.balance_curve = balance_curve_;
        res.events_processed = events_processed_;
        res.total_fills = total_fills_;
        res.trades.reserve(compact_trades_.size());

        for (const auto& t : compact_trades_) {
            std::string sym;
            if (registry) {
                sym = std::string(registry->symbol_of(t.symbol_id));
            }
            if (sym.empty()) {
                sym = "SYM_" + std::to_string(t.symbol_id);
            }
            res.trades.push_back(TradeRecord{
                std::move(sym), t.side, t.entry_price, t.exit_price, t.size,
                t.pnl, t.mfe, t.mae, t.holding_seconds, t.exit_reason, t.multiplier
            });
        }

        res.metrics = calculate_performance_metrics(
            res.equity_curve, res.trades, cfg_.initial_cash,
            cfg_.periods_per_year, cfg_.risk_free_rate, res.balance_curve, {}, res.timestamps);
        return res;
    }

    TensorEngineResult run_slice(const BinaryMmapFeed& feed,
                                 size_t start_idx,
                                 size_t end_idx,
                                 const ParameterizedStrategyConfig& strat_cfg,
                                 const SymbolRegistry* registry = nullptr) {
        prepare(feed, start_idx, end_idx);
        replay_prepared(feed, start_idx, end_idx, strat_cfg);
        return finalize_result(registry);
    }

    TensorEngineResult run(const BinaryMmapFeed& feed,
                           const ParameterizedStrategyConfig& strat_cfg,
                           const SymbolRegistry* registry = nullptr) {
        return run_slice(feed, 0, feed.total_events(), strat_cfg, registry);
    }
};

} // namespace curb
