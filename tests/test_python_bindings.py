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


if __name__ == "__main__":
    test_python_strategy_and_monte_carlo()
    test_1m_event_throughput()