import sys
import os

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
    assert book.best_bid_tick() == -1
    assert book.best_ask_tick() == -1

    book.set_level(curb.CompactSide.Buy, 100, 2500, 10)
    book.set_level(curb.CompactSide.Sell, 105, 1500, 6)

    assert book.best_bid_tick() == 100
    assert book.best_bid_volume() == 2500
    assert book.best_ask_tick() == 105
    assert book.best_ask_volume() == 1500
    assert book.spread_ticks() == 5

    book.apply_delta(curb.CompactSide.Buy, 100, -500, -2)
    assert book.best_bid_volume() == 2000

    book.clear_level(curb.CompactSide.Buy, 100)
    assert book.best_bid_tick() == -1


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
    lat = gw_stoch.total_latency_ns(100)
    assert lat > 0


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
    import tempfile
    import struct

    if tmp_path_str is None:
        td = tempfile.mkdtemp()
    else:
        td = tmp_path_str
    dat_path = os.path.join(td, "wfo_test_events.dat")

    # generate 100 64-byte compact market events
    with open(dat_path, "wb") as f:
        for i in range(100):
            ts = 1_000_000_000 + i * 1_000_000_000
            order_id = 1000 + i
            px_ticks = 1000 + (i % 5) * 5
            qty = 100
            sym_id = 1
            action = 3 if i % 2 == 0 else 0 # alternate trade and quote
            side = 0 if i % 4 == 0 else 1
            board = 0
            flags = 0
            padding = b"\x00" * 34
            record = struct.pack("<qQiIHBBBB34s", ts, order_id, px_ticks, qty, sym_id, action, side, board, flags, padding)
            assert len(record) == 64
            f.write(record)

    cfg1 = curb.ParameterizedStrategyConfig()
    cfg1.shark_score_entry_long = 0.50

    cfg2 = curb.ParameterizedStrategyConfig()
    cfg2.shark_score_entry_long = 0.70

    metrics_list = curb.run_parallel_wfo([cfg1, cfg2], [dat_path], 50_000_000.0, 2)
    assert len(metrics_list) == 2
    for m in metrics_list:
        assert hasattr(m, "total_net_profit")
        assert hasattr(m, "sharpe_ratio")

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
