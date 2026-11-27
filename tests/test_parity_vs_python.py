import tempfile
from pathlib import Path
import polars as pl
import curb

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"


def py_get_fraksi_tick(price: float) -> float:
    px = float(price)
    if px < 200.0:
        return 1.0
    if px < 500.0:
        return 2.0
    if px < 2000.0:
        return 5.0
    if px < 5000.0:
        return 10.0
    return 25.0


def py_idx_fee(price: float, shares: int, is_buy: bool) -> float:
    notional = price * shares
    rate = 0.001515 if is_buy else 0.002515
    return max(notional * rate, 5000.0)


def test_fraksi_and_fee_parity():
    fraksi = curb.IdxFraksi()
    for px in [50.0, 199.0, 200.0, 498.0, 500.0, 1995.0, 2000.0, 4990.0, 5000.0, 9250.0]:
        assert fraksi.tick_size(px) == py_get_fraksi_tick(px), f"Tick mismatch at {px}"

    fee_model = curb.IdxEquityFeeModel()
    for px, shares in [(150.0, 1000), (284.0, 50000), (9000.0, 1100)]:
        for side, is_buy in [(curb.Side.Buy, True), (curb.Side.Sell, False)]:
            f = curb.Fill()
            f.side = side
            f.price = px
            f.quantity = shares
            cpp_fee = fee_model.calculate_fee(f)
            ref_fee = py_idx_fee(px, shares, is_buy)
            assert abs(cpp_fee - ref_fee) < 1e-9, f"Fee mismatch: {cpp_fee} vs {ref_fee}"
    print("[PASS] IdxFraksi & IdxEquityFeeModel bit-for-bit parity verified.")


def _run_queue_parity_check(target_px: float, queue_ahead_shares: int, order_shares: int, trades_ts_px_sh):
    ref_rem_ahead = queue_ahead_shares
    ref_rem_order = order_shares
    ref_filled_shares = 0
    for _, px, sh in trades_ts_px_sh:
        if px < target_px:
            fill_now = min(ref_rem_order, sh)
            ref_filled_shares += fill_now
            ref_rem_order -= fill_now
            ref_rem_ahead = 0
        elif px == target_px:
            dep = min(ref_rem_ahead, sh)
            ref_rem_ahead -= dep
            rem_vol = sh - dep
            if ref_rem_ahead == 0 and rem_vol > 0:
                fill_now = min(ref_rem_order, rem_vol)
                ref_filled_shares += fill_now
                ref_rem_order -= fill_now
        if ref_rem_order == 0:
            break

    class ParityQueueStrategy(curb.IStrategy):
        def __init__(self):
            super().__init__()
            self.submitted = False
            self.filled_shares = 0

        def on_init(self, ctx: curb.StrategyContext):
            ctx.register_instrument(curb.InstrumentSpec.idx_equity("DEWA", 0.0, 0.0, 0.0))

        def on_quote(self, q: curb.MarketEvent, ctx: curb.StrategyContext):
            if not self.submitted:
                ctx.buy_limit("DEWA", target_px, order_shares)
                self.submitted = True

        def on_fill(self, fill: curb.Fill, ctx: curb.StrategyContext):
            self.filled_shares += fill.quantity

    events = []
    q_ev = curb.MarketEvent(0, "DEWA", curb.EventType.Quote, target_px, queue_ahead_shares)
    q_ev.side = curb.Side.Buy
    events.append(q_ev)
    for ts_ns, px, sh in trades_ts_px_sh:
        events.append(curb.MarketEvent(ts_ns, "DEWA", curb.EventType.Trade, px, sh))

    engine = curb.BacktestEngine(initial_cash=100_000_000.0, gateway_latency_ns=0)
    fee_model = curb.IdxEquityFeeModel()
    tick_rule = curb.IdxFraksi()
    engine.set_fee_model(fee_model)
    engine.set_tick_rule(tick_rule)

    strat = ParityQueueStrategy()
    res = engine.run(events, strat)
    assert strat.filled_shares == ref_filled_shares, (
        f"FIFO queue depletion mismatch: curb={strat.filled_shares} vs python_ref={ref_filled_shares}"
    )
    return res, strat.filled_shares, ref_filled_shares


def test_synthetic_nonzero_queue_parity_and_tearsheet():
    # always runs even in CI without local parquet fixtures
    queue_ahead_shares = 10_000
    order_shares = 5_000
    target_px = 344.0
    trades = [
        (1_000_000_000, 344.0, 4_000),   # depletes queue_ahead to 6,000
        (2_000_000_000, 344.0, 7_500),   # clears remaining 6,000, fills 1,500
        (3_000_000_000, 342.0, 2_000),   # trade-through fills 2,000
        (4_000_000_000, 344.0, 3_000),   # fills remaining 1,500
    ]
    res, cpp_filled, py_filled = _run_queue_parity_check(target_px, queue_ahead_shares, order_shares, trades)
    assert cpp_filled == 5_000 and py_filled == 5_000

    with tempfile.TemporaryDirectory() as tmp_dir:
        out_png = Path(tmp_dir) / "tearsheet.png"
        mc = res.run_monte_carlo(num_paths=200, ruin_threshold=0.15, seed=42)
        fig, _ = curb.plot_tearsheet(res, mc_result=mc, save_path=out_png)
        import matplotlib.pyplot as plt
        plt.close(fig)
        assert out_png.exists() and out_png.stat().st_size > 10_000


def test_real_idx_queue_depletion_and_tearsheet():
    sym_dir = DATA_DIR / "idx_data" / "date=20260922" / "symbol=DEWA"
    if not (sym_dir / "order_queue.parquet").exists():
        return

    oq = pl.read_parquet(sym_dir / "order_queue.parquet")
    rt = pl.read_parquet(sym_dir / "running_trades.parquet").reverse()
    if "market_board" in rt.columns:
        rt = rt.filter(pl.col("market_board") == "RG")

    # pick a traded price level that actually has non-zero open queue depth ahead
    traded_prices = set(float(p) for p in rt["price"].unique().to_list())
    open_by_px = (
        oq.filter(
            (pl.col("action_type") == "ACTION_TYPE_BUY")
            & (pl.col("status") == "ORDER_STATUS_OPEN")
        )
        .group_by("price")
        .agg(pl.col("open").sum().alias("open_sum"))
        .sort("price", descending=True)
    )
    target_px = None
    open_lots_ahead = 0
    for row in open_by_px.iter_rows(named=True):
        px = float(row["price"])
        if px in traded_prices and int(row["open_sum"]) > 0:
            target_px = px
            open_lots_ahead = int(row["open_sum"])
            break

    assert target_px is not None and open_lots_ahead > 0
    order_shares = 50 * 100
    queue_ahead_shares = open_lots_ahead * 100
    assert queue_ahead_shares > 0

    times = rt["time"].str.split(":")
    secs = (
        times.list.get(0).cast(pl.Int64) * 3600
        + times.list.get(1).cast(pl.Int64) * 60
        + times.list.get(2).cast(pl.Int64)
    ).to_list()
    trades = [
        (int(ts_s) * 1_000_000_000, float(px), int(lot) * 100)
        for ts_s, px, lot in zip(secs, rt["price"].to_list(), rt["lot"].to_list())
    ]

    res, cpp_filled, py_filled = _run_queue_parity_check(target_px, queue_ahead_shares, order_shares, trades)
    print(
        f"[PASS] Real DEWA FIFO queue depletion parity verified "
        f"(px={target_px}, queue_ahead={queue_ahead_shares:,} shares, filled={cpp_filled:,} == {py_filled:,})."
    )

    with tempfile.TemporaryDirectory() as tmp_dir:
        out_png = Path(tmp_dir) / "tearsheet.png"
        mc = res.run_monte_carlo(num_paths=500, ruin_threshold=0.15, seed=42)
        fig, _ = curb.plot_tearsheet(res, mc_result=mc, save_path=out_png)
        import matplotlib.pyplot as plt
        plt.close(fig)
        assert out_png.exists() and out_png.stat().st_size > 10_000


if __name__ == "__main__":
    test_fraksi_and_fee_parity()
    test_synthetic_nonzero_queue_parity_and_tearsheet()
    test_real_idx_queue_depletion_and_tearsheet()
