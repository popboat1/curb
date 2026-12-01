import time
import curb_py as curb


class PyRemoraStrategy(curb.IStrategy):
    def __init__(self):
        super().__init__()
        self.fills = 0

    def on_init(self, ctx: curb.StrategyContext):
        ctx.register_instrument(curb.InstrumentSpec.idx_equity("BBCA", 9000.0, 10800.0, 7200.0))

    def on_bar(self, bar: curb.MarketEvent, ctx: curb.StrategyContext):
        pos = ctx.get_position("BBCA")
        if bar.timestamp_ns == 1_000_000_000 and pos.is_flat():
            # Calculate lot-aligned position size via Fractional Kelly
            qty = ctx.fractional_kelly_qty("BBCA", bar.close, 0.60, 2.0, 0.25, 0.20)
            ctx.buy_limit("BBCA", bar.close, qty)
        elif bar.timestamp_ns == 3_000_000_000 and not pos.is_flat():
            ctx.sell_limit("BBCA", bar.close, pos.quantity)

    def on_fill(self, fill: curb.Fill, ctx: curb.StrategyContext):
        self.fills += 1


class NoOpCBenchStrategy(curb.IStrategy):
    def __init__(self):
        super().__init__()


def test_python_strategy_and_monte_carlo():
    engine = curb.BacktestEngine(initial_cash=100_000_000.0, gateway_latency_ns=0)
    fee_model = curb.IdxEquityFeeModel()
    tick_rule = curb.IdxFraksi()
    engine.set_fee_model(fee_model)
    engine.set_tick_rule(tick_rule)

    q_ask = curb.MarketEvent(500_000_000, "BBCA", curb.EventType.Quote, 9000.0, 5000)
    q_ask.side = curb.Side.Sell

    b1 = curb.MarketEvent(1_000_000_000, "BBCA", curb.EventType.Bar)
    b1.close = 9000.0
    b1.volume = 5000

    b2 = curb.MarketEvent(2_000_000_000, "BBCA", curb.EventType.Bar)
    b2.close = 9500.0
    b2.volume = 5000

    q_bid = curb.MarketEvent(2_500_000_000, "BBCA", curb.EventType.Quote, 9400.0, 5000)
    q_bid.side = curb.Side.Buy

    b3 = curb.MarketEvent(3_000_000_000, "BBCA", curb.EventType.Bar)
    b3.close = 9400.0
    b3.volume = 5000

    strat = PyRemoraStrategy()
    res = engine.run([q_ask, b1, b2, q_bid, b3], strat)

    assert strat.fills == 2, f"Expected 2 fills, got {strat.fills}"
    assert len(res.trades) == 1
    assert abs(res.trades[0].pnl - 398_996.40) < 1e-2  # 440,000 gross minus buy & sell IDX fees
    assert res.metrics.total_trades == 1
    assert res.metrics.win_rate == 1.0

    mc = res.run_monte_carlo(num_paths=10_000, ruin_threshold=0.15, seed=42)
    assert mc.num_paths == 10_000
    assert mc.ruin_probability == 0.0
    print("[PASS] Python IStrategy lifecycle, Kelly sizing, IDX fees, and 10k Monte Carlo verified.")


def test_1m_event_throughput():
    n_events = 1_000_000
    events = [
        curb.MarketEvent(i * 1_000_000, "BBCA", curb.EventType.Trade, 9000.0, 100)
        for i in range(1, n_events + 1)
    ]

    engine = curb.BacktestEngine(initial_cash=100_000_000.0, gateway_latency_ns=0)
    strat = NoOpCBenchStrategy()

    t0 = time.perf_counter()
    res = engine.run(events, strat)
    elapsed = time.perf_counter() - t0

    throughput = n_events / elapsed
    assert res.events_processed == n_events
    print(f"[PASS] Processed {n_events:,} events in {elapsed*1000:.1f} ms ({throughput:,.0f} events/sec)")


def test_synchronous_order_validation_and_on_reject_callback():
    class SyncGuardStrategy(curb.IStrategy):
        def __init__(self):
            super().__init__()
            self.buy_results = {}
            self.sell_results = {}

        def on_init(self, ctx: curb.StrategyContext):
            ctx.register_instrument(curb.InstrumentSpec.idx_equity("BBCA", 9000.0, 10800.0, 7200.0))

        def on_trade(self, t: curb.MarketEvent, ctx: curb.StrategyContext):
            if self.buy_results:
                return
            self.buy_results = {
                "zero_qty": ctx.buy_limit("BBCA", 9000.0, 0)[1],
                "neg_px": ctx.buy_limit("BBCA", -5.0, 100)[1],
                "bad_lot": ctx.buy_limit("BBCA", 9000.0, 50)[1],
                "bad_tick": ctx.buy_limit("BBCA", 9010.0, 100)[1],
                "oob_hi": ctx.buy_limit("BBCA", 11000.0, 100)[1],
                "oob_lo": ctx.buy_limit("BBCA", 7000.0, 100)[1],
                "no_cash": ctx.buy_limit("BBCA", 9000.0, 10_000)[1],
            }
            self.sell_results = {
                "zero_qty": ctx.sell_limit("BBCA", 9000.0, 0)[1],
                "neg_px": ctx.sell_limit("BBCA", -5.0, 100)[1],
                "bad_lot": ctx.sell_limit("BBCA", 9000.0, 50)[1],
                "bad_tick": ctx.sell_limit("BBCA", 9010.0, 100)[1],
                "oob_hi": ctx.sell_limit("BBCA", 11000.0, 100)[1],
                "no_shares": ctx.sell_limit("BBCA", 9000.0, 100)[1],
            }

    eng = curb.BacktestEngine(initial_cash=10_000_000.0, gateway_latency_ns=0)
    tick = curb.IdxFraksi()
    eng.set_tick_rule(tick)
    strat = SyncGuardStrategy()
    eng.run([curb.MarketEvent(1_000_000_000, "BBCA", curb.EventType.Trade, 9000.0, 100)], strat)

    assert strat.buy_results == {
        "zero_qty": curb.RejectReason.InvalidPriceOrQty,
        "neg_px": curb.RejectReason.InvalidPriceOrQty,
        "bad_lot": curb.RejectReason.InvalidLot,
        "bad_tick": curb.RejectReason.InvalidTick,
        "oob_hi": curb.RejectReason.PriceOutOfLimits,
        "oob_lo": curb.RejectReason.PriceOutOfLimits,
        "no_cash": curb.RejectReason.InsufficientCash,
    }
    assert strat.sell_results == {
        "zero_qty": curb.RejectReason.InvalidPriceOrQty,
        "neg_px": curb.RejectReason.InvalidPriceOrQty,
        "bad_lot": curb.RejectReason.InvalidLot,
        "bad_tick": curb.RejectReason.InvalidTick,
        "oob_hi": curb.RejectReason.PriceOutOfLimits,
        "no_shares": curb.RejectReason.InsufficientCash,
    }

    # delayed gateway rejection via PyStrategy::on_reject when limits tighten mid-flight
    class DelayedRejectStrategy(curb.IStrategy):
        def __init__(self):
            super().__init__()
            self.submitted_oid = 0
            self.rejects = []
            self.cash_released = False

        def on_init(self, ctx: curb.StrategyContext):
            ctx.register_instrument(curb.InstrumentSpec.idx_equity("BBCA", 9000.0, 10800.0, 7200.0))

        def on_trade(self, t: curb.MarketEvent, ctx: curb.StrategyContext):
            if self.submitted_oid == 0:
                oid, rsn = ctx.buy_limit("BBCA", 10500.0, 100)
                assert rsn == curb.RejectReason.Ok
                self.submitted_oid = oid

        def on_reject(self, order_id: int, reason: curb.RejectReason, ctx: curb.StrategyContext):
            self.rejects.append((order_id, reason))
            self.cash_released = abs(ctx.available_cash() - ctx.cash()) < 1e-6

    eng_lat = curb.BacktestEngine(initial_cash=10_000_000.0, gateway_latency_ns=10_000_000)
    eng_lat.set_tick_rule(tick)
    e1 = curb.MarketEvent(100_000_000, "BBCA", curb.EventType.Trade, 9000.0, 100)
    e2 = curb.MarketEvent(105_000_000, "BBCA", curb.EventType.Trade, 9000.0, 100)
    e2.ara_price = 10000.0
    e2.arb_price = 8000.0
    e3 = curb.MarketEvent(115_000_000, "BBCA", curb.EventType.Trade, 9000.0, 100)

    dstrat = DelayedRejectStrategy()
    eng_lat.run([e1, e2, e3], dstrat)
    assert dstrat.rejects == [(dstrat.submitted_oid, curb.RejectReason.PriceOutOfLimits)]
    assert dstrat.cash_released


def test_options_futures_and_fractional_crypto_scaling():
    import os
    import struct
    import tempfile

    def run_backtest_pair(spec, cash, buy_px, sell_px, qty, trade_vol):
        class TwoLeg(curb.IStrategy):
            def __init__(self):
                super().__init__()
                self.buy_rsn = None
                self.bought = False
                self.sold = False

            def on_init(self, ctx: curb.StrategyContext):
                ctx.register_instrument(spec)

            def on_trade(self, t: curb.MarketEvent, ctx: curb.StrategyContext):
                pos = ctx.get_position(spec.symbol).quantity
                if not self.bought and pos == 0:
                    _, self.buy_rsn = ctx.buy_limit(spec.symbol, buy_px, qty)
                    self.bought = True
                elif not self.sold and pos == qty and abs(t.price - sell_px) < 1e-9:
                    ctx.sell_limit(spec.symbol, sell_px, qty)
                    self.sold = True

        eng = curb.BacktestEngine(initial_cash=cash, gateway_latency_ns=0)
        fee = curb.BpsFeeModel(5.0, 5.0)
        eng.set_fee_model(fee)
        events = [
            curb.MarketEvent(1_000_000_000, spec.symbol, curb.EventType.Trade, buy_px, trade_vol),
            curb.MarketEvent(2_000_000_000, spec.symbol, curb.EventType.Trade, buy_px, trade_vol),
            curb.MarketEvent(3_000_000_000, spec.symbol, curb.EventType.Trade, sell_px, trade_vol),
            curb.MarketEvent(4_000_000_000, spec.symbol, curb.EventType.Trade, sell_px, trade_vol),
        ]
        st = TwoLeg()
        return st, eng.run(events, st)

    # 1. Options (multiplier=100, qty_precision=0): 1 contract @ 25 -> 30, 5 bps
    opt = curb.InstrumentSpec()
    opt.symbol, opt.multiplier, opt.lot_size, opt.qty_precision = "SPX_C", 100.0, 1, 0
    st_opt, res_opt = run_backtest_pair(opt, 50_000.0, 25.0, 30.0, 1, 10)
    assert st_opt.buy_rsn == curb.RejectReason.Ok
    assert abs(sum(f.fee for f in res_opt.fills) - 2.75) < 1e-9
    assert abs(res_opt.metrics.total_net_profit - 497.25) < 1e-9
    assert abs(res_opt.metrics.turnover - (2500.0 / 50_000.0)) < 1e-9

    # 2. Futures (multiplier=5.0, qty_precision=0): 2 contracts @ 1000 -> 1020, 5 bps
    fut = curb.InstrumentSpec()
    fut.symbol, fut.multiplier, fut.lot_size, fut.qty_precision = "BTC_F", 5.0, 1, 0
    st_fut, res_fut = run_backtest_pair(fut, 100_000.0, 1000.0, 1020.0, 2, 10)
    assert st_fut.buy_rsn == curb.RejectReason.Ok
    assert abs(res_fut.fills[0].fee - 5.0) < 1e-9
    assert abs(res_fut.fills[1].fee - 5.10) < 1e-9
    assert abs(res_fut.metrics.turnover - (10_000.0 / 100_000.0)) < 1e-9

    # 3. Fractional crypto (multiplier=1.0, qty_precision=8): 0.01 BTC @ 60k on 10k account
    btc = curb.InstrumentSpec()
    btc.symbol, btc.multiplier, btc.lot_size, btc.qty_precision = "BTC", 1.0, 1, 8
    st_btc, res_btc = run_backtest_pair(btc, 10_000.0, 60_000.0, 62_000.0, 1_000_000, 10_000_000)
    assert st_btc.buy_rsn == curb.RejectReason.Ok
    assert abs(res_btc.fills[0].fee - 0.30) < 1e-9
    assert abs(res_btc.fills[0].notional() - 600.0) < 1e-9
    assert abs(res_btc.metrics.total_net_profit - (20.0 - 0.61)) < 1e-9

    # 4. Verify TensorEngine matches options and fractional crypto fees/notional
    with tempfile.TemporaryDirectory() as td:
        for name, spec, cash, entry_px, exit_px, qty, book_q, tp2, exp_net, exp_to in (
            ("opt.dat", opt, 50_000.0, 25, 30, 1, 10, 0.15, 497.25, 2500.0 / 50_000.0),
            ("btc.dat", btc, 10_000.0, 60_000, 62_000, 1_000_000, 2_000_000, 0.02, 20.0 - 0.61, 600.0 / 10_000.0),
        ):
            p = os.path.join(td, name)
            recs = []
            oid = 1
            for k, (bp, bq, ap, aq, tp, tq) in enumerate((
                (entry_px, book_q, entry_px + 1, max(1, book_q // 10), entry_px, book_q),
                (entry_px, book_q, entry_px + 1, max(1, book_q // 10), entry_px, book_q * 4),
                (exit_px, book_q * 4, exit_px + 1, max(1, book_q // 10), exit_px, book_q),
            )):
                ts = 1_700_000_000_000_000_000 + k * 1_000_000_000
                recs.append(struct.pack("<qQiIHBBBB34s", ts, oid, bp, 0, 0, curb.CompactAction.Reset.value, curb.CompactSide.Buy.value, 0, 0, b"\x00" * 34)); oid += 1
                recs.append(struct.pack("<qQiIHBBBB34s", ts + 1, oid, bp, bq, 0, curb.CompactAction.Modify.value, curb.CompactSide.Buy.value, 0, 0, b"\x00" * 34)); oid += 1
                recs.append(struct.pack("<qQiIHBBBB34s", ts + 2, oid, ap, aq, 0, curb.CompactAction.Modify.value, curb.CompactSide.Sell.value, 0, 0, b"\x00" * 34)); oid += 1
                recs.append(struct.pack("<qQiIHBBBB34s", ts + 3, oid, tp, tq, 0, curb.CompactAction.Trade.value, curb.CompactSide.Buy.value, 0, 0, b"\x00" * 34)); oid += 1
            with open(p, "wb") as fh:
                for r in recs:
                    fh.write(r)

            tcfg = curb.TensorEngineConfig()
            tcfg.initial_cash = cash
            tcfg.tick_value = 1.0
            tcfg.use_idx_tick_rule = False
            tcfg.buy_fee_rate = 0.0005
            tcfg.sell_fee_rate = 0.0005
            tcfg.min_ticket_fee = 0.0
            tcfg.default_spec = spec

            scfg = curb.ParameterizedStrategyConfig()
            scfg.shark_score_entry_long = 0.25
            scfg.take_profit_1 = 0.50
            scfg.take_profit_2 = tp2
            scfg.fixed_order_quantity = qty
            scfg.use_ev_router = False

            tres = curb.TensorEngine(tcfg).run(curb.BinaryMmapFeed(p), scfg)
            assert tres.total_fills == 2
            assert len(tres.trades) == 1
            assert abs(tres.metrics.total_net_profit - exp_net) < 1e-6
            assert abs(tres.metrics.turnover - exp_to) < 1e-6


def test_sanitizer_statutory_ara_arb_without_tick_jump_masking():
    san_cfg = curb.SanitizeConfig()
    san_cfg.max_tick_jump_pct = 0.0
    san_cfg.enforce_statutory_bounds = True
    san_cfg.arb_regime = curb.IdxArbRegime.AutoByDate

    eng = curb.BacktestEngine(initial_cash=100_000_000.0)
    eng.register_instrument(curb.InstrumentSpec.idx_equity("BBRI", prev_close=4000.0, ara=4800.0, arb=3720.0))
    san = curb.DataSanitizer(san_cfg)
    eng.set_sanitizer(san)

    # 2026-10-21 WIB (>= kOct2026Arb7StartNs)
    t0 = 1_792_515_600 * 1_000_000_000
    evs = [
        curb.MarketEvent(t0 + 1, "BBRI", curb.EventType.Trade, 4000.0, 100),  # valid
        curb.MarketEvent(t0 + 2, "BBRI", curb.EventType.Trade, 4900.0, 100),  # dropped: > ARA 4800
        curb.MarketEvent(t0 + 3, "BBRI", curb.EventType.Trade, 3600.0, 100),  # dropped: < ARB 3720
        curb.MarketEvent(t0 + 4, "BBRI", curb.EventType.Trade, 4500.0, 100),  # valid (+12.5% jump, inside bounds)
    ]
    res = eng.run(evs, curb.IStrategy())
    assert res.events_processed == 2
    assert res.events_dropped == 2

    # verify MarketEvent statutory limit properties are read-write from Python
    ev = curb.MarketEvent(t0 + 5, "BBRI", curb.EventType.Trade, 4100.0, 100)
    ev.ara_price = 4800.0
    ev.arb_price = 3720.0
    ev.prev_close = 4000.0
    assert (ev.ara_price, ev.arb_price, ev.prev_close) == (4800.0, 3720.0, 4000.0)


def test_python_package_hygiene_and_rcparams_isolation():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import curb as curb_pkg

    # from curb import * must succeed with no missing __all__ entries
    ns = {}
    exec("from curb import *", ns)
    for expected in ("plot_equity", "plot_drawdown", "plot_monte_carlo", "plot_tearsheet"):
        assert expected in ns
    for removed in ("apply_theme", "new_canvas", "style_axis", "add_tag",
                    "pad_ylim_top", "place_end_labels", "animate_orderbook", "animate_strategy"):
        assert not hasattr(curb_pkg, removed)
        assert not hasattr(curb_pkg.plotting, removed)

    # calling plot_* must leave caller's global rcParams untouched
    eng = curb_pkg.BacktestEngine(initial_cash=100_000.0)
    strat = curb_pkg.IStrategy()
    res = eng.run([
        curb_pkg.MarketEvent(1_000_000_000, "T", curb_pkg.EventType.Trade, 100.0, 10),
        curb_pkg.MarketEvent(2_000_000_000, "T", curb_pkg.EventType.Trade, 105.0, 10),
    ], strat)
    mc = res.run_monte_carlo(num_paths=50, ruin_threshold=0.15, seed=42)

    before = dict(plt.rcParams)
    fig1, _ = curb_pkg.plot_equity(res)
    fig2, _ = curb_pkg.plot_drawdown(res)
    fig3, _ = curb_pkg.plot_monte_carlo(mc)
    fig4, _ = curb_pkg.plot_tearsheet(res, mc_result=mc)
    for fig in (fig1, fig2, fig3, fig4):
        plt.close(fig)
    assert dict(plt.rcParams) == before


def test_backtest_engine_inline_kwargs_keep_alive():
    import gc

    class KwargsAuditStrategy(curb.IStrategy):
        def __init__(self):
            super().__init__()
            self.bad_tick_reason = None
            self.bought = False
            self.sold = False

        def on_init(self, ctx: curb.StrategyContext):
            ctx.register_instrument(curb.InstrumentSpec.idx_equity("BBCA", 9000.0, 10800.0, 7200.0))

        def on_trade(self, t: curb.MarketEvent, ctx: curb.StrategyContext):
            if self.bad_tick_reason is None:
                # 9010 is off the 25-idr tick grid for >= 5000
                _, self.bad_tick_reason = ctx.buy_limit("BBCA", 9010.0, 100)
            pos = ctx.get_position("BBCA").quantity
            if not self.bought and pos == 0:
                ctx.buy_limit("BBCA", 9000.0, 100)
                self.bought = True
            elif not self.sold and pos == 100 and t.price == 9100.0:
                ctx.sell_limit("BBCA", 9100.0, 100)
                self.sold = True

    # pass temporary fee_model, tick_rule, and sanitizer inline and force gc before run
    eng = curb.BacktestEngine(
        initial_cash=10_000_000.0,
        gateway_latency_ns=0,
        fee_model=curb.IdxEquityFeeModel(),
        tick_rule=curb.IdxFraksi(),
        sanitizer=curb.DataSanitizer(),
    )
    gc.collect()
    gc.collect()

    ng_dirty = curb.MarketEvent(500_000_000, "BBCA", curb.EventType.Trade, 9000.0, 100)
    ng_dirty.market_board = "NG"
    events = [
        ng_dirty,
        curb.MarketEvent(1_000_000_000, "BBCA", curb.EventType.Trade, 9000.0, 500),
        curb.MarketEvent(2_000_000_000, "BBCA", curb.EventType.Trade, 9000.0, 500),
        curb.MarketEvent(3_000_000_000, "BBCA", curb.EventType.Trade, 9100.0, 500),
        curb.MarketEvent(4_000_000_000, "BBCA", curb.EventType.Trade, 9100.0, 500),
    ]
    strat = KwargsAuditStrategy()
    res = eng.run(events, strat)

    assert res.events_dropped == 1
    assert strat.bad_tick_reason == curb.RejectReason.InvalidTick
    assert len(res.fills) == 2
    assert abs(res.fills[0].fee - 5000.0) < 1e-9
    assert abs(res.fills[1].fee - 5000.0) < 1e-9


def test_bars_from_df_and_star_import():
    import polars as pl
    import curb as curb_pkg

    raw = {
        "timestamp_ns": [1_000_000_000, 2_000_000_000],
        "symbol": ["BBCA", "BBCA"],
        "open": [9000.0, 9025.0],
        "high": [9050.0, 9075.0],
        "low": [8975.0, 9000.0],
        "close": [9025.0, 9050.0],
        "volume": [1000, 1500],
    }
    feats = [[0.25, -0.5], [0.75, 0.1]]
    ev_dict = curb_pkg.bars_from_df(raw, features=feats)
    assert len(ev_dict) == 2
    assert ev_dict[0].event_type == curb_pkg.EventType.Bar
    assert ev_dict[0].symbol == "BBCA"
    assert ev_dict[0].open == 9000.0 and ev_dict[0].close == 9025.0 and ev_dict[0].volume == 1000
    assert ev_dict[1].features == [0.75, 0.1]

    df_pl = pl.DataFrame({
        "timestamp": [1_000_000_000, 2_000_000_000],
        "open": [100.0, 102.0],
        "high": [103.0, 105.0],
        "low": [99.0, 101.0],
        "close": [102.0, 104.0],
        "volume": [500, 600],
    })
    ev_pl = curb_pkg.bars_from_df(df_pl, symbol="DEWA")
    assert len(ev_pl) == 2
    assert ev_pl[0].symbol == "DEWA" and ev_pl[1].close == 104.0 and ev_pl[1].volume == 600

    ns = {}
    exec("from curb import *", ns)
    assert "bars_from_df" in ns


if __name__ == "__main__":
    test_python_strategy_and_monte_carlo()
    test_1m_event_throughput()