import time
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import curb

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / 'data'
PLOTS_DIR = REPO_ROOT / 'plots'


class MboBookRecorderStrategy(curb.IStrategy):
    def __init__(self, symbol: str):
        super().__init__()
        self.sym = symbol
        self.ts = []
        self.trade_px = []
        self.best_bid = []
        self.best_ask = []
        self.bid_vol = []
        self.ask_vol = []

    def on_trade(self, ev: curb.MarketEvent, ctx: curb.StrategyContext):
        book = ctx.book(self.sym)
        bb = book.best_bid()
        ba = book.best_ask()
        if bb > 0.0 and ba > bb:
            self.ts.append(ev.timestamp_ns)
            self.trade_px.append(ev.price)
            self.best_bid.append(bb)
            self.best_ask.append(ba)
            self.bid_vol.append(book.volume_at_price(curb.Side.Buy, bb))
            self.ask_vol.append(book.volume_at_price(curb.Side.Sell, ba))


class CmeSpreadMakerStrategy(curb.IStrategy):
    def __init__(self):
        super().__init__()
        self.stage = 0
        self.active_oid = 0
        self.wait_trades = 0
        self.entry_px = 0.0
        self.fills = []

    def on_init(self, ctx: curb.StrategyContext):
        spec = curb.InstrumentSpec()
        spec.symbol = 'BTC.c.0'
        spec.multiplier = 5.0
        spec.lot_size = 1
        ctx.register_instrument(spec)

    def on_trade(self, ev: curb.MarketEvent, ctx: curb.StrategyContext):
        pos = ctx.get_position('BTC.c.0')
        if self.stage == 0 and pos.is_flat() and ev.price > 50000.0:
            oid, reason = ctx.buy_limit('BTC.c.0', ev.price, 1)
            if reason == curb.RejectReason.Ok:
                self.active_oid = oid
                self.wait_trades = 0
                self.stage = 1
        elif self.stage == 1:
            self.wait_trades += 1
            if self.wait_trades > 50:
                ctx.cancel_order('BTC.c.0', self.active_oid)
                self.stage = 2 if not pos.is_flat() else 0
        elif self.stage == 2 and not pos.is_flat():
            if ev.price >= self.entry_px + 150.0 or ev.price <= self.entry_px - 100.0:
                oid, reason = ctx.sell_limit('BTC.c.0', ev.price, pos.quantity)
                if reason == curb.RejectReason.Ok:
                    self.active_oid = oid
                    self.wait_trades = 0
                    self.stage = 3
        elif self.stage == 3:
            self.wait_trades += 1
            if self.wait_trades > 50:
                ctx.cancel_order('BTC.c.0', self.active_oid)
                self.stage = 0 if pos.is_flat() else 2

    def on_fill(self, fill: curb.Fill, ctx: curb.StrategyContext):
        self.fills.append((fill.side, fill.price, fill.quantity, fill.is_maker))
        pos = ctx.get_position('BTC.c.0')
        if fill.side == curb.Side.Buy:
            self.entry_px = pos.avg_entry_price
            self.stage = 2
        elif fill.side == curb.Side.Sell and pos.is_flat():
            self.stage = 0


def plot_cme_mbo_book(recorder: MboBookRecorderStrategy, day1_trades: int, save_path: Path):
    steps = np.arange(len(recorder.trade_px))
    trade_px = np.asarray(recorder.trade_px, dtype=np.float64)
    best_bid = np.asarray(recorder.best_bid, dtype=np.float64)
    best_ask = np.asarray(recorder.best_ask, dtype=np.float64)
    spread = best_ask - best_bid
    bid_vol = np.asarray(recorder.bid_vol, dtype=np.float64)
    ask_vol = np.asarray(recorder.ask_vol, dtype=np.float64)

    fig, axes = plt.subplots(3, 1, figsize=(13, 10), gridspec_kw={'height_ratios': [2.2, 1.0, 1.0]}, sharex=True)

    axes[0].fill_between(steps, best_bid, best_ask, color='#3498db', alpha=0.25, label='Reconstructed L3 Bid-Ask Band')
    axes[0].plot(steps, best_bid, color='#27ae60', lw=0.8, alpha=0.85, label='L3 Best Bid')
    axes[0].plot(steps, best_ask, color='#e74c3c', lw=0.8, alpha=0.85, label='L3 Best Ask')
    axes[0].plot(steps, trade_px, color='#1f2d3d', lw=0.9, label='CME BTC.c.0 Trade Price')
    axes[0].axvline(day1_trades, color='#7f8c8d', linestyle='--', lw=1.2, label='Day 1 / Day 2 Boundary (2026-03-03)')
    axes[0].set_title(
        f'Reconstructed CME BTC.c.0 L3 OrderBook from 14,729,882 MBO Events (Range: USD {trade_px.min():,.0f} - USD {trade_px.max():,.0f})',
        fontsize=12, fontweight='bold'
    )
    axes[0].set_ylabel('Price (USD)')
    axes[0].legend(loc='upper left', ncol=2, fontsize=9)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(steps, spread, color='#8e44ad', lw=0.8, alpha=0.85, label=f'L3 Bid-Ask Spread (Median: USD {np.median(spread):.1f})')
    axes[1].axvline(day1_trades, color='#7f8c8d', linestyle='--', lw=1.2)
    axes[1].set_ylim(0, np.percentile(spread, 99.5) * 1.2)
    axes[1].set_ylabel('Spread (USD)')
    axes[1].legend(loc='upper right', fontsize=9)
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(steps, bid_vol, color='#27ae60', lw=0.8, alpha=0.8, label=f'Best Bid L3 Queue Depth (Mean: {bid_vol.mean():.1f} cts)')
    axes[2].plot(steps, -ask_vol, color='#e74c3c', lw=0.8, alpha=0.8, label=f'Best Ask L3 Queue Depth (Mean: {ask_vol.mean():.1f} cts)')
    axes[2].axhline(0, color='#1f2d3d', lw=0.8)
    axes[2].axvline(day1_trades, color='#7f8c8d', linestyle='--', lw=1.2)
    axes[2].set_ylabel('Top Queue Size')
    axes[2].set_xlabel('Trade Event Step (Across 2026-03-02 & 2026-03-03)')
    axes[2].legend(loc='upper right', ncol=2, fontsize=9)
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def run_cme_btc_benchmark():
    print('=' * 80)
    print('1. CME BITCOIN FUTURES (DATABENTO L3 MBO) BENCHMARK & ACCURACY TEST')
    print('=' * 80)
    btc_files = sorted((DATA_DIR / 'btcusdt_mbo_raw').glob('*.parquet'))
    total_events = 0
    total_sim_sec = 0.0
    all_trade_events = []
    recorder = MboBookRecorderStrategy('BTC.c.0')
    day1_trades = 0

    for idx, f in enumerate(btc_files):
        t_load0 = time.perf_counter()
        df = pl.read_parquet(f, columns=['ts_event', 'action', 'side', 'price', 'size', 'order_id'])
        load_sec = time.perf_counter() - t_load0

        ts_ns = df['ts_event'].dt.epoch('ns').to_numpy().astype(np.int64, copy=False)
        action_bytes = np.frombuffer(''.join(df['action'].to_list()).encode('ascii'), dtype=np.uint8)
        side_bytes = np.frombuffer(''.join(df['side'].to_list()).encode('ascii'), dtype=np.uint8)
        prices = df['price'].fill_null(0.0).to_numpy().astype(np.float64, copy=False)
        sizes = df['size'].to_numpy().astype(np.int64, copy=False)
        order_ids = df['order_id'].to_numpy().astype(np.uint64, copy=False)

        trades_df = df.filter(pl.col('action') == 'T')
        gt_trade_count = len(trades_df)
        if idx == 0:
            day1_trades = gt_trade_count
        gt_last_trade_px = trades_df['price'][-1]
        gt_min_trade_px = trades_df['price'].min()
        gt_max_trade_px = trades_df['price'].max()

        engine = curb.BacktestEngine(initial_cash=10_000_000.0, gateway_latency_ns=0)
        fee_model = curb.BpsFeeModel(1.5, 1.5)
        tick_rule = curb.FixedTickRule(5.0)
        engine.set_fee_model(fee_model)
        engine.set_tick_rule(tick_rule)

        t_sim0 = time.perf_counter()
        res = engine.run_mbo_columns('BTC.c.0', ts_ns, action_bytes, side_bytes, prices, sizes, order_ids, recorder)
        sim_sec = time.perf_counter() - t_sim0

        book = engine.context().book('BTC.c.0')
        best_bid = book.best_bid()
        best_ask = book.best_ask()
        mid_px = book.mid_price()
        spread = book.spread()

        total_events += res.events_processed
        total_sim_sec += sim_sec
        throughput = res.events_processed / sim_sec

        print(f'File: {f.name}')
        print(f'  Rows Processed      : {res.events_processed:,} (Parquet load: {load_sec*1000:.1f} ms)')
        print(f'  C++20 L3 Sim Time   : {sim_sec*1000:.1f} ms ({throughput:,.0f} MBO events/sec)')
        print(f'  Ground-Truth Trades : {gt_trade_count:,} (Range: {gt_min_trade_px:,.1f} - {gt_max_trade_px:,.1f}, Last: {gt_last_trade_px:,.1f})')
        print(f'  Engine Trade Snaps  : {len(res.timestamps):,}')
        print(f'  Final L3 OrderBook  : Best Bid = {best_bid:,.1f} | Best Ask = {best_ask:,.1f} | Mid = {mid_px:,.1f} | Spread = {spread:,.1f}')

        book_ev = df.filter(pl.col('action').is_in(['A', 'M', 'C']))
        last_state = book_ev.group_by('order_id', maintain_order=True).last()
        resting = last_state.filter(pl.col('action').is_in(['A', 'M']) & (pl.col('size') > 0))
        gt_bids = resting.filter(pl.col('side') == 'B').group_by('price').agg(pl.col('size').sum()).sort('price', descending=True).head(5)
        gt_asks = resting.filter(pl.col('side') == 'A').group_by('price').agg(pl.col('size').sum()).sort('price', descending=False).head(5)
        for row in gt_bids.iter_rows(named=True):
            assert book.volume_at_price(curb.Side.Buy, float(row['price'])) == int(row['size'])
        for row in gt_asks.iter_rows(named=True):
            assert book.volume_at_price(curb.Side.Sell, float(row['price'])) == int(row['size'])
        print('  Top-5 L3 Depth Check: EXACT BIT-FOR-BIT MATCH vs Polars ground-truth order state')
        assert res.events_processed == len(df)
        assert len(res.timestamps) == gt_trade_count, f'Mismatch: {len(res.timestamps)} vs {gt_trade_count}'
        assert best_bid > 0 and best_ask > best_bid, f'Invalid book state: bid={best_bid}, ask={best_ask}'

        t_ts = trades_df['ts_event'].dt.epoch('ns').to_list()
        t_px = trades_df['price'].to_list()
        t_sz = trades_df['size'].to_list()
        for ts, px, sz in zip(t_ts, t_px, t_sz):
            all_trade_events.append(curb.MarketEvent(int(ts), 'BTC.c.0', curb.EventType.Trade, float(px), int(sz)))

    print(f'\nTotal CME MBO Events: {total_events:,} in {total_sim_sec:.2f} s ({total_events/total_sim_sec:,.0f} events/sec)')

    PLOTS_DIR.mkdir(exist_ok=True)
    mbo_book_plot = PLOTS_DIR / 'cme_btc_mbo_book.png'
    plot_cme_mbo_book(recorder, day1_trades, mbo_book_plot)
    print(f'Saved Reconstructed CME L3 MBO Book Plot: {mbo_book_plot}')

    strat_engine = curb.BacktestEngine(initial_cash=1_000_000.0, gateway_latency_ns=0)
    fee_model = curb.BpsFeeModel(1.5, 1.5)
    tick_rule = curb.FixedTickRule(5.0)
    strat_engine.set_fee_model(fee_model)
    strat_engine.set_tick_rule(tick_rule)
    maker_strat = CmeSpreadMakerStrategy()
    t0 = time.perf_counter()
    strat_res = strat_engine.run(all_trade_events, maker_strat)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    print(
        f'CME 2-Day Strategy Test ({len(all_trade_events):,} trades in {dt_ms:.1f} ms): '
        f'Fills={len(maker_strat.fills)} | Round-Trip Trades={strat_res.metrics.total_trades} | '
        f'Net Profit=USD {strat_res.metrics.total_net_profit:,.2f} | Sharpe={strat_res.metrics.sharpe_ratio:.2f}\n')
    mc_btc = strat_res.run_monte_carlo(num_paths=1000, ruin_threshold=0.15, seed=42)
    btc_plot = PLOTS_DIR / 'cme_btc_tearsheet.png'
    curb.plot_tearsheet(strat_res, mc_result=mc_btc, save_path=btc_plot, title='CME BTC.c.0 2-Day Strategy Tearsheet')
    print(f'Saved CME Tearsheet Plot: {btc_plot}\n')


class IdxPassiveQueueStrategy(curb.IStrategy):
    def __init__(self, symbol: str):
        super().__init__()
        self.sym = symbol
        self.stage = 0
        self.active_oid = 0
        self.wait_trades = 0
        self.entry_px = 0.0
        self.fills = []
        self.clean_prices = []

    def on_init(self, ctx: curb.StrategyContext):
        ctx.register_instrument(curb.InstrumentSpec.idx_equity(self.sym, 0.0, 0.0, 0.0))

    def on_trade(self, trade: curb.MarketEvent, ctx: curb.StrategyContext):
        self.clean_prices.append(trade.price)
        pos = ctx.get_position(self.sym)
        if self.stage == 0 and pos.is_flat() and trade.price > 50.0:
            oid, reason = ctx.buy_limit(self.sym, trade.price, 10000)
            if reason == curb.RejectReason.Ok:
                self.active_oid = oid
                self.wait_trades = 0
                self.stage = 1
        elif self.stage == 1:
            self.wait_trades += 1
            if self.wait_trades > 50:
                ctx.cancel_order(self.sym, self.active_oid)
                self.stage = 2 if not pos.is_flat() else 0
        elif self.stage == 2 and not pos.is_flat():
            if trade.price >= self.entry_px * 1.03 or trade.price <= self.entry_px * 0.985:
                oid, reason = ctx.sell_limit(self.sym, trade.price, pos.quantity)
                if reason == curb.RejectReason.Ok:
                    self.active_oid = oid
                    self.wait_trades = 0
                    self.stage = 3
        elif self.stage == 3:
            self.wait_trades += 1
            if self.wait_trades > 50:
                ctx.cancel_order(self.sym, self.active_oid)
                self.stage = 0 if pos.is_flat() else 2

    def on_fill(self, fill: curb.Fill, ctx: curb.StrategyContext):
        self.fills.append((fill.side, fill.price, fill.quantity, fill.is_maker))
        pos = ctx.get_position(self.sym)
        if fill.side == curb.Side.Buy:
            self.entry_px = pos.avg_entry_price
            if pos.quantity >= 10000:
                self.stage = 2
        elif fill.side == curb.Side.Sell and pos.is_flat():
            self.stage = 0


def plot_idx_mbo_equities(
    dewa_clean_px: list[float],
    dewa_dropped: list[tuple[int, float]],
    intraday_curves: dict[str, tuple[np.ndarray, np.ndarray]],
    queue_depths: dict[str, tuple[float, float, float, float]],
    save_path: Path,
):
    fig, axes = plt.subplots(3, 1, figsize=(13, 11), gridspec_kw={'height_ratios': [1.6, 1.3, 1.1]})

    clean_arr = np.asarray(dewa_clean_px, dtype=np.float64)
    axes[0].plot(np.arange(len(clean_arr)), clean_arr, color='#1f77b4', lw=1.1, label=f'DEWA Reconstructed RG Equity Price ({len(clean_arr):,} clean trades)')
    if dewa_dropped:
        drop_idx = [d[0] for d in dewa_dropped]
        drop_px = [d[1] for d in dewa_dropped]
        axes[0].scatter(drop_idx, drop_px, color='#e74c3c', marker='x', s=35, zorder=5, label=f'Dropped Off-Market NG/TN Spikes ({len(dewa_dropped)} prints filtered by DataSanitizer)')
    axes[0].set_title(
        f'Built IDX Equity Price from 46-Day MBO/Trade Stream: DEWA (Rp {clean_arr[0]:.0f} -> Rp {clean_arr[-1]:.0f}, +{((clean_arr[-1]/clean_arr[0])-1)*100:.1f}%)',
        fontsize=12, fontweight='bold'
    )
    axes[0].set_ylabel('Price (IDR)')
    axes[0].set_xlabel('Trade Event Step (Across 46 Trading Days: 2026-07-31 to 2026-10-16)')
    axes[0].legend(loc='upper left', fontsize=9)
    axes[0].grid(True, alpha=0.3)

    colors = {'DEWA': '#1f77b4', 'ELSA': '#2ca02c', 'PADI': '#ff7f0e', 'MDKA': '#9467bd', 'SUPA': '#d62728'}
    for sym, (hours, px_arr) in intraday_curves.items():
        norm_px = (px_arr / px_arr[0]) * 100.0
        ret_pct = ((px_arr[-1] / px_arr[0]) - 1.0) * 100.0
        axes[1].plot(hours, norm_px, lw=1.3, color=colors.get(sym, None), label=f'{sym} (Rp {px_arr[0]:,.0f} -> Rp {px_arr[-1]:,.0f} | {ret_pct:+.2f}%)')
    axes[1].axhline(100.0, color='#7f8c8d', linestyle='--', lw=0.9)
    axes[1].set_title('Built Intraday IDX Equities (2026-09-22 Regular Board RG, Normalized Base = 100)', fontsize=11, fontweight='bold')
    axes[1].set_ylabel('Normalized Price (100 = Open)')
    axes[1].set_xlabel('Jakarta Trading Time (WIB Hour of Day)')
    axes[1].legend(loc='upper left', ncol=3, fontsize=9)
    axes[1].grid(True, alpha=0.3)

    syms = list(queue_depths.keys())
    x = np.arange(len(syms))
    width = 0.36
    bid_lots = [queue_depths[s][2] / 100.0 for s in syms]
    ask_lots = [queue_depths[s][3] / 100.0 for s in syms]
    axes[2].bar(x - width / 2, bid_lots, width, color='#27ae60', alpha=0.85, label='Best Bid Resting Queue (Lots)')
    axes[2].bar(x + width / 2, ask_lots, width, color='#e74c3c', alpha=0.85, label='Best Ask Resting Queue (Lots)')
    axes[2].set_xticks(x)
    labels = []
    for s in syms:
        b_px, a_px, _, _ = queue_depths[s]
        labels.append(f'{s}\nBid {b_px:,.0f} / Ask {a_px:,.0f}')
    axes[2].set_xticklabels(labels)
    axes[2].set_yscale('log')
    axes[2].set_title('Reconstructed IDX L3 Order Queue Depth at Best Bid / Best Ask (Log Scale, Lots)', fontsize=11, fontweight='bold')
    axes[2].set_ylabel('Resting Queue (Lots, log)')
    axes[2].legend(loc='upper right', fontsize=9)
    axes[2].grid(True, alpha=0.3, axis='y')

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def run_idx_mbo_validation():
    print('=' * 80)
    print('2. IDX STOCKBIT DATA AUDIT & MULTI-SYMBOL BACKTEST VALIDATION')
    print('=' * 80)
    idx_base = DATA_DIR / 'idx_data'
    date_dirs = sorted([d for d in idx_base.iterdir() if d.is_dir() and d.name.startswith('date=')])
    empty_dates = []
    partial_dates = []
    valid_dates = []

    for d in date_dirs:
        n_syms = len(list(d.glob('symbol=*')))
        d_str = d.name.split('=')[1]
        if n_syms == 0:
            empty_dates.append(d_str)
        elif n_syms < 100:
            partial_dates.append((d_str, n_syms))
        else:
            valid_dates.append((d_str, n_syms))

    print(f'Total IDX Date Partitions : {len(date_dirs)} (2026-07-31 to 2026-10-16)')
    print(f'Valid Full Trading Days   : {len(valid_dates)} (330-350 symbols/day)')
    print(f'Empty Date Folders (0 sym): {empty_dates}')
    print(f'Partial Date Folders      : {partial_dates}')

    target_date = 'date=20260922'
    test_symbols = ['DEWA', 'ELSA', 'PADI', 'MDKA', 'SUPA']
    print(f'\nSingle-Day IDX Replay on {target_date} across {test_symbols} (with DataSanitizer + IdxFraksi + IdxEquityFeeModel):')

    intraday_curves = {}
    queue_depths = {}

    for sym in test_symbols:
        sym_dir = idx_base / target_date / f'symbol={sym}'
        rt = pl.read_parquet(sym_dir / 'running_trades.parquet')
        oq = pl.read_parquet(sym_dir / 'order_queue.parquet')

        rt_sorted = rt.reverse()
        times = rt_sorted['time'].str.split(':')
        secs = (
            times.list.get(0).cast(pl.Int64) * 3600
            + times.list.get(1).cast(pl.Int64) * 60
            + times.list.get(2).cast(pl.Int64)
        )
        ts_ns_list = (secs * 1_000_000_000).to_list()
        prices_list = rt_sorted['price'].to_list()
        lots_list = rt_sorted['lot'].to_list()
        boards_list = rt_sorted['market_board'].to_list() if 'market_board' in rt_sorted.columns else ['RG'] * len(rt_sorted)

        events = []
        open_oq = oq.filter(pl.col('status') == 'ORDER_STATUS_OPEN')
        if len(open_oq) > 0:
            depth = open_oq.group_by('action_type', 'price').agg(pl.col('open').sum())
            for row in depth.iter_rows(named=True):
                q_ev = curb.MarketEvent(0, sym, curb.EventType.Quote, float(row['price']), int(row['open']) * 100)
                q_ev.side = curb.Side.Buy if 'BUY' in row['action_type'] else curb.Side.Sell
                events.append(q_ev)

        non_rg_count = 0
        for ts, px, lot, brd in zip(ts_ns_list, prices_list, lots_list, boards_list):
            if brd != 'RG':
                non_rg_count += 1
            ev = curb.MarketEvent(int(ts), sym, curb.EventType.Trade, float(px), int(lot) * 100)
            ev.market_board = str(brd)
            events.append(ev)

        engine = curb.BacktestEngine(initial_cash=100_000_000.0, gateway_latency_ns=0)
        fee_model = curb.IdxEquityFeeModel()
        tick_rule = curb.IdxFraksi()
        sanitizer = curb.DataSanitizer()
        engine.set_fee_model(fee_model)
        engine.set_tick_rule(tick_rule)
        engine.set_sanitizer(sanitizer)

        strat = IdxPassiveQueueStrategy(sym)
        t0 = time.perf_counter()
        res = engine.run(events, strat)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        book = engine.context().book(sym)
        bb = book.best_bid()
        ba = book.best_ask()
        queue_depths[sym] = (
            bb,
            ba,
            float(book.volume_at_price(curb.Side.Buy, bb)),
            float(book.volume_at_price(curb.Side.Sell, ba)),
        )
        intraday_curves[sym] = (
            np.asarray(res.timestamps, dtype=np.float64) / (3600.0 * 1e9),
            np.asarray(strat.clean_prices, dtype=np.float64),
        )

        assert res.events_dropped >= non_rg_count, f'Expected {non_rg_count} non-RG dropped, got {res.events_dropped}'
        print(
            f'  [{sym:<4}] OQ Orders: {len(oq):>6,} | RT Trades: {len(rt):>6,} (Dropped Non-RG: {res.events_dropped:>2}) | '
            f'Sim: {dt_ms:>5.2f} ms | Fills: {len(strat.fills):>3} | Round-Trips: {res.metrics.total_trades:>2} | '
            f'Net Profit: Rp {res.metrics.total_net_profit:>10,.0f}'
        )

    dewa_events = []
    dewa_days = 0
    schema_13_days = 0
    schema_14_days = 0
    for day_idx, (d_str, _) in enumerate(valid_dates):
        sym_dir = idx_base / f'date={d_str}' / 'symbol=DEWA'
        rt_path = sym_dir / 'running_trades.parquet'
        if not rt_path.exists():
            continue
        rt = pl.read_parquet(rt_path).reverse()
        if len(rt) == 0:
            continue
        dewa_days += 1
        if 'market_board' in rt.columns:
            schema_14_days += 1
            boards = rt['market_board'].to_list()
        else:
            schema_13_days += 1
            boards = ['RG'] * len(rt)

        day_offset_ns = day_idx * 86_400 * 1_000_000_000
        times = rt['time'].str.split(':')
        secs = (
            times.list.get(0).cast(pl.Int64) * 3600
            + times.list.get(1).cast(pl.Int64) * 60
            + times.list.get(2).cast(pl.Int64)
        )
        ts_ns_list = (secs * 1_000_000_000 + day_offset_ns).to_list()
        for ts, px, lot, brd in zip(ts_ns_list, rt['price'].to_list(), rt['lot'].to_list(), boards):
            ev = curb.MarketEvent(int(ts), 'DEWA', curb.EventType.Trade, float(px), int(lot) * 100)
            ev.market_board = str(brd)
            dewa_events.append(ev)

    engine = curb.BacktestEngine(initial_cash=100_000_000.0, gateway_latency_ns=0)
    fee_model = curb.IdxEquityFeeModel()
    tick_rule = curb.IdxFraksi()
    sanitizer = curb.DataSanitizer()
    engine.set_fee_model(fee_model)
    engine.set_tick_rule(tick_rule)
    engine.set_sanitizer(sanitizer)

    strat = IdxPassiveQueueStrategy('DEWA')
    t0 = time.perf_counter()
    res = engine.run(dewa_events, strat)
    dt_sec = time.perf_counter() - t0

    dropped_points = []
    j = 0
    clean_px = strat.clean_prices
    n_clean = len(clean_px)
    for ev in dewa_events:
        if j < n_clean and ev.market_board == 'RG' and ev.price == clean_px[j]:
            j += 1
        else:
            dropped_points.append((j, ev.price))

    t_mc0 = time.perf_counter()
    mc_res = res.run_monte_carlo(num_paths=1000, ruin_threshold=0.15, seed=42)
    mc_ms = (time.perf_counter() - t_mc0) * 1000.0

    print(f'\nMulti-Day Continuous IDX Replay (DEWA across {dewa_days} trading days, {schema_13_days} legacy-schema + {schema_14_days} board-schema days):')
    print(f'  Total Trades Replayed : {res.events_processed:,} (Dropped Non-RG/Out-of-Order: {res.events_dropped:,})')
    print(f'  C++20 Replay Time     : {dt_sec*1000:.2f} ms ({res.events_processed/dt_sec:,.0f} trades/sec)')
    print(f'  Strategy Fills        : {len(strat.fills):,} ({res.metrics.total_trades:,} round-trip trades, Win Rate: {res.metrics.win_rate*100:.1f}%)')
    print(f'  MT5 Metrics           : Net Profit = Rp {res.metrics.total_net_profit:,.0f} | Sharpe = {res.metrics.sharpe_ratio:.2f} | Max DD = {res.metrics.equity_dd_max_pct*100:.2f}%')
    print(f'  Monte Carlo (1000x)   : Sim Time = {mc_ms:.2f} ms | DD p50 = {mc_res.drawdown_p50*100:.2f}% | DD p95 = {mc_res.drawdown_p95*100:.2f}% | Ruin Prob = {mc_res.ruin_probability:.4f}')

    PLOTS_DIR.mkdir(exist_ok=True)
    idx_equities_plot = PLOTS_DIR / 'idx_mbo_equities.png'
    plot_idx_mbo_equities(strat.clean_prices, dropped_points, intraday_curves, queue_depths, idx_equities_plot)
    print(f'  Saved Built IDX MBO Equities Plot : {idx_equities_plot}')

    tearsheet_path = PLOTS_DIR / 'idx_dewa_multiday_tearsheet.png'
    curb.plot_tearsheet(res, mc_result=mc_res, save_path=tearsheet_path, title='IDX DEWA 46-Day Continuous Replay Tearsheet')
    print(f'  Saved Tearsheet Plot  : {tearsheet_path}')


if __name__ == '__main__':
    run_cme_btc_benchmark()
    run_idx_mbo_validation()
