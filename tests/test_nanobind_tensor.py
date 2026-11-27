import os
import struct
import sys
import tempfile

try:
    import curb_py as curb
except ImportError:
    build_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "build"))
    if build_dir not in sys.path:
        sys.path.insert(0, build_dir)
    import curb_py as curb


def test_compact_market_event_attributes():
    ev = curb.CompactMarketEvent()
    ev.timestamp_ns = 1_000_000_000
    ev.order_id = 9999
    ev.price_ticks = 250
    ev.quantity = 500
    ev.symbol_id = 42
    ev.action = curb.CompactAction.Add.value
    ev.side = curb.CompactSide.Buy.value
    ev.board = curb.CompactBoard.Regular.value
    ev.flags = 1

    assert ev.timestamp_ns == 1_000_000_000
    assert ev.order_id == 9999
    assert ev.price_ticks == 250
    assert ev.quantity == 500
    assert ev.symbol_id == 42
    assert ev.action == curb.CompactAction.Add.value
    assert ev.side == curb.CompactSide.Buy.value
    assert ev.board == curb.CompactBoard.Regular.value
    assert ev.flags == 1


def test_flat_orderbook_operations():
    book = curb.FlatOrderBook()
    book.init_bounds(50, 150)
    assert not book.has_bid()
    assert not book.has_ask()
    assert book.best_bid_tick() == curb.FlatOrderBook.NO_TICK
    assert book.best_ask_tick() == curb.FlatOrderBook.NO_TICK

    book.set_level(curb.CompactSide.Buy, 100, 2500, 10)
    book.set_level(curb.CompactSide.Sell, 105, 1500, 6)

    assert book.has_bid()
    assert book.has_ask()
    assert not book.is_crossed()
    assert book.best_bid_tick() == 100
    assert book.best_bid_volume() == 2500
    assert book.best_ask_tick() == 105
    assert book.best_ask_volume() == 1500
    assert book.spread_ticks() == 5

    book.apply_delta(curb.CompactSide.Buy, 100, -500, -2)
    assert book.best_bid_volume() == 2000

    book.clear_level(curb.CompactSide.Buy, 100)
    assert not book.has_bid()
    assert book.best_bid_tick() == curb.FlatOrderBook.NO_TICK


def test_symbol_registry():
    reg = curb.SymbolRegistry()
    assert reg.size() == 0

    id0 = reg.intern("BBCA")
    id1 = reg.intern("BBRI")
    id2 = reg.intern("BBCA") # re-intern same symbol

    assert id0 == 0
    assert id1 == 1
    assert id2 == 0
    assert reg.size() == 2
    assert reg.lookup(0) == "BBCA"
    assert reg.lookup(1) == "BBRI"


def test_fast_fifo_queue_matcher():
    matcher = curb.FastFifoQueueMatcher()

    req = curb.OrderRequest()
    req.order_id = 777
    req.symbol_id = 1
    req.side = curb.Side.Buy
    req.price = 100.0
    req.quantity = 1000
    req.explicit_queue_ahead = 2000

    reason = matcher.submit_order(req)
    assert reason == curb.RejectReason.Ok

    # trade print that depletes queue
    fills = matcher.on_market_trade(1, 100, 3000, 1_000_000_000)
    assert len(fills) == 1
    assert fills[0].quantity == 1000
    assert fills[0].price == 100.0


def test_stochastic_gateway():
    gw_zero = curb.StochasticGateway(curb.GatewayMode.ZeroLatency)
    assert gw_zero.total_latency_ns(100) == 0

    gw_stoch = curb.StochasticGateway(curb.GatewayMode.RealisticStochastic, 42)
    lat = gw_stoch.total_latency_ns(distance_km=100)
    assert lat > 0
    gw_stoch.sample_wire_latency_ns(distance_km=50)
    gw_stoch.set_seed(42)
    assert gw_stoch.total_latency_ns(distance_km=100) == lat


def test_dangling_temporary_lifetimes_and_edge_cases():
    # temporary BinaryMmapFeed().next() and BacktestEngine().context().book() must stay valid
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "single.dat")
        rec = struct.pack(
            "<qQiIHBBBB34s",
            123456789,
            42,
            -1,
            500,
            0,
            curb.CompactAction.Add.value,
            curb.CompactSide.Buy.value,
            0,
            0,
            b"\x00" * 34,
        )
        with open(p, "wb") as f:
            f.write(rec)
        ev = curb.BinaryMmapFeed(p).next()
        assert ev is not None
        assert ev.order_id == 42
        assert ev.price_ticks == -1

    book = curb.BacktestEngine(100_000_000.0).context().book("BBCA")
    book.update_level(curb.Side.Buy, 9000.0, 100)
    assert book.best_bid() == 9000.0

    # uninitialized FlatOrderBook + negative tick -1
    uninit = curb.FlatOrderBook()
    uninit.set_level(curb.CompactSide.Buy, 10, 100, 1)
    assert not uninit.has_bid()

    signed_fb = curb.FlatOrderBook()
    signed_fb.init_bounds(-5, 5)
    signed_fb.set_level(curb.CompactSide.Buy, -1, 200, 1)
    assert signed_fb.has_bid()
    assert signed_fb.best_bid_tick() == -1

    # bad path in parallel WFO raises cleanly instead of std::terminate
    import pytest
    cfg = curb.ParameterizedStrategyConfig()
    with pytest.raises(RuntimeError):
        curb.run_parallel_wfo([cfg], os.path.join(tempfile.gettempdir(), "no_such_curb_file.dat"), 10, 5)


def test_parameterized_strategy():
    cfg = curb.ParameterizedStrategyConfig()
    cfg.shark_score_entry_long = 0.60
    cfg.take_profit_1 = 0.05
    cfg.allow_short = True

    strat = curb.ParameterizedStrategy(cfg)
    score = strat.calculate_shark_score(3000, 1000, 500.0, 0.8)
    assert score > 0.50

    neg_score = strat.calculate_shark_score(500, 3000, -800.0, -0.7)
    assert neg_score < -0.50


def test_run_parallel_wfo(tmp_path_str=None):
    if tmp_path_str is None:
        td = tempfile.mkdtemp()
    else:
        td = tmp_path_str
    dat_path = os.path.join(td, "wfo_test_events.dat")

    # generate 300 64-byte compact market events with imbalanced depth + oscillating prices
    with open(dat_path, "wb") as f:
        for i in range(300):
            ts = 1_700_000_000_000_000_000 + i * 1_000_000_000
            order_id = 1000 + i
            phase = (i // 30) % 4
            px_ticks = 1000
            if phase == 1:
                px_ticks = 1060
            elif phase == 2:
                px_ticks = 1120
            elif phase == 3:
                px_ticks = 960
            sym_id = 0
            board = 0
            flags = 0
            padding = b"\x00" * 34
            if i % 3 == 0:
                action = curb.CompactAction.Modify.value
                side = curb.CompactSide.Buy.value
                qty = 4000
            elif i % 3 == 1:
                action = curb.CompactAction.Modify.value
                side = curb.CompactSide.Sell.value
                qty = 500
                px_ticks += 5
            else:
                action = curb.CompactAction.Trade.value
                side = curb.CompactSide.Buy.value
                qty = 1500
            record = struct.pack("<qQiIHBBBB34s", ts, order_id, px_ticks, qty, sym_id, action, side, board, flags, padding)
            assert len(record) == 64
            f.write(record)

    cfg1 = curb.ParameterizedStrategyConfig()
    cfg1.shark_score_entry_long = 0.50

    cfg2 = curb.ParameterizedStrategyConfig()
    cfg2.shark_score_entry_long = 0.65

    folds = curb.run_parallel_wfo(
        [cfg1, cfg2],
        dat_path,
        train_window=120,
        test_window=60,
        step_size=60,
        purge_gap=10,
        embargo_gap=5,
        initial_cash=50_000_000.0,
        num_threads=2,
    )
    assert len(folds) == 2
    assert folds[0].train_end + 10 == folds[0].test_start
    assert sum(f.oos_metrics.total_trades for f in folds) > 0

    grid_metrics = curb.run_parallel_grid([cfg1, cfg2], [dat_path], 50_000_000.0, 2)
    assert len(grid_metrics) == 2
    assert grid_metrics[0].total_trades > 0

    if tmp_path_str is None:
        try:
            os.remove(dat_path)
            os.rmdir(td)
        except OSError:
            pass


if __name__ == "__main__":
    test_compact_market_event_attributes()
    test_flat_orderbook_operations()
    test_symbol_registry()
    test_fast_fifo_queue_matcher()
    test_stochastic_gateway()
    test_parameterized_strategy()
    test_run_parallel_wfo()
    print("All python tensor nanobind tests passed!")
