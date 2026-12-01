import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

S = 1_000_000_000  # nanoseconds per second
WIB = timezone(timedelta(hours=7))

# 64-byte c++ CompactMarketEvent layout (cache-line aligned)
COMPACT_DTYPE = np.dtype([
    ("timestamp_ns", "<i8"),
    ("order_id", "<u8"),
    ("price_ticks", "<i4"),
    ("quantity", "<u4"),
    ("symbol_id", "<u2"),
    ("action", "u1"),
    ("side", "u1"),
    ("board", "u1"),
    ("flags", "u1"),
    ("pad", "S34"),
])
assert COMPACT_DTYPE.itemsize == 64


def bootstrap_curb(repo_url="https://github.com/popboat1/curb.git"):
    # build inside colab only when no compiled extension exists
    in_colab = "google.colab" in sys.modules
    if in_colab and not Path("/content/curb/build").exists():
        subprocess.run(["pip", "install", "-q", "polars", "yfinance"], check=True)
        url = os.environ.get("CURB_REPO_URL", repo_url)
        subprocess.run(["git", "clone", "--depth", "1", url, "/content/curb"], check=True)
        subprocess.run([
            "cmake", "-S", "/content/curb", "-B", "/content/curb/build",
            "-DCMAKE_BUILD_TYPE=Release", "-DCURB_BUILD_TESTS=OFF",
            f"-DPython_EXECUTABLE={sys.executable}",
        ], check=True)
        subprocess.run(["cmake", "--build", "/content/curb/build", "-j4"], check=True)

    root = next(
        (p for p in (Path.cwd(), *Path.cwd().parents, Path("/content/curb")) if (p / "build").exists()),
        Path.cwd(),
    )
    for p in (root / "build", root / "python"):
        if p.exists() and str(p) not in sys.path:
            sys.path.insert(0, str(p))

    import curb
    return curb, root


def parse_idx_time_ns(series, day_str):
    # anchor wall-clock hh:mm:ss strings to jakarta midnight in exact int64 nanoseconds
    midnight_ns = int(datetime.strptime(day_str, "%Y%m%d").replace(tzinfo=WIB).timestamp()) * S
    if series.dtype != pl.String:
        ns = series.dt.epoch("ns").cast(pl.Int64)
        return ns - 7 * 3600 * S if getattr(series.dtype, "time_zone", None) is None else ns
    clock = series.str.replace(r"^.*[T ]", "").str.replace(r"([+-]\d{2}:?\d{2}|Z)$", "")
    parts = clock.str.split(".")
    hms = parts.list.get(0).str.split(":")
    secs = hms.list.get(0).cast(pl.Int64) * 3600 + hms.list.get(1).cast(pl.Int64) * 60 + hms.list.get(2).cast(pl.Int64)
    frac = parts.list.get(1, null_on_oob=True).fill_null("0").str.slice(0, 9).str.pad_end(9, "0").cast(pl.Int64)
    return midnight_ns + secs * S + frac


def set_event_features(ev, feat_dict):
    # adapt cleanly whether c++ binds MarketEvent.features as a dict or vector
    try:
        ev.features = feat_dict
    except TypeError:
        ev.features = [float(v) for v in feat_dict.values()]


def load_1m_bars(root, symbol="BNBR", max_rows=3000):
    p = root / "data" / "test_1m" / f"{symbol}.parquet"
    if p.exists():
        df = pl.read_parquet(p).sort("timestamp").tail(max_rows)
        # normalize unix seconds/ms/us timestamps into int64 nanoseconds expected by curb
        med = int(df["timestamp"].abs().median())
        if 0 < med < 10**11:
            df = df.with_columns((pl.col("timestamp") * 1_000_000_000).alias("timestamp"))
        elif 0 < med < 10**14:
            df = df.with_columns((pl.col("timestamp") * 1_000_000).alias("timestamp"))
        elif 0 < med < 10**17:
            df = df.with_columns((pl.col("timestamp") * 1_000).alias("timestamp"))
        return df, f"local ({p.name})"

    # colab fallback: deterministic 1m bar series matching test_1m schema
    rng = np.random.default_rng(7)
    n = 1500
    t0 = 1_785_000_000 * S
    flow = rng.normal(0.0, 1.0, n)
    drift = 0.0004 * np.tanh(np.convolve(flow, np.ones(8) / 8.0, mode="same"))
    close = np.round(120.0 * np.exp(np.cumsum(drift + rng.normal(0.0, 0.004, n)))).clip(50, 500)
    df = pl.DataFrame({
        "timestamp": t0 + np.arange(n, dtype=np.int64) * 60 * S,
        "symbol": [symbol] * n,
        "open": np.roll(close, 1),
        "high": close + rng.integers(0, 3, n),
        "low": np.maximum(50.0, close - rng.integers(0, 3, n)),
        "close": close.astype(np.float64),
        "volume": rng.integers(500, 15_000, n).astype(np.float64),
        "l1_ofi": (flow * 0.6).astype(np.float64),
        "prior_top3_percent": (18.0 + 14.0 * np.tanh(flow)).astype(np.float64),
        "prior_foreign_net_val": (flow * 2.5e9).astype(np.float64),
        "prior_smart_money_ratio": (0.5 + 0.35 * np.tanh(flow)).astype(np.float64),
        "ihsg_ret_1m": rng.normal(0.0, 0.0008, n),
        "vpin_penalty": np.clip(0.2 + 0.3 * np.abs(flow), 0.0, 1.0),
    })
    return df, "synthetic fallback"


def load_idx_alt_snapshot(root, symbol="BBRI"):
    # inspect raw stockbit broker_summary, market_detector, ihsg flow, and macro_daily
    idx_dir = root / "data" / "idx_data"
    if idx_dir.exists():
        days = sorted([
            d.name.split("=")[1] for d in idx_dir.glob("date=*")
            if (d / f"symbol={symbol}" / "broker_summary.parquet").exists()
            and (d / f"symbol={symbol}" / "market_detector.parquet").exists()
        ])
        if days:
            d = days[-1]
            bs = pl.read_parquet(idx_dir / f"date={d}" / f"symbol={symbol}" / "broker_summary.parquet")
            md = pl.read_parquet(idx_dir / f"date={d}" / f"symbol={symbol}" / "market_detector.parquet")
            ihsg_p = idx_dir / f"date={d}" / "symbol=IHSG" / "ihsg_market_summary.parquet"
            macro_p = idx_dir / f"date={d}" / "macro" / "macro_daily.parquet"
            ihsg = pl.read_parquet(ihsg_p) if ihsg_p.exists() else None
            macro = pl.read_parquet(macro_p) if macro_p.exists() else None
            return {"date": d, "symbol": symbol, "broker_summary": bs, "market_detector": md,
                    "ihsg_summary": ihsg, "macro_daily": macro, "source": f"local ({d})"}

    # colab fallback matching exact parquet columns
    bs = pl.DataFrame({
        "broker_code": ["AK", "BK", "ZP", "YP", "PD"],
        "side": ["BUY", "BUY", "BUY", "SELL", "SELL"],
        "type": ["Asing", "Asing", "Asing", "Lokal", "Lokal"],
        "val": [8.4e10, 5.1e10, 3.2e10, 4.9e10, 3.8e10],
    })
    md = pl.DataFrame({"broker_accdist": ["Big Acc"], "top3_percent": [24.6], "total_buyer": [28], "total_seller": [41]})
    ihsg = pl.DataFrame({
        "net_foreign_val": [1.42e12],
        "foreign_buy_val": [5.12e12],
        "foreign_sell_val": [3.70e12],
        "total_val": [1.28e13],
    })
    macro = pl.DataFrame({"ticker": ["^GSPC", "^DJI"], "name": ["SP500", "DOW30"], "close": [6120.5, 44810.2]})
    return {"date": "SYNTH", "symbol": symbol, "broker_summary": bs, "market_detector": md,
            "ihsg_summary": ihsg, "macro_daily": macro, "source": "synthetic fallback"}


def load_pair_ticks(curb, root, sym_a="HUMI", sym_b="GTSI", max_days=15):
    # load chronological tick prints for two correlated idx symbols
    idx_dir = root / "data" / "idx_data"
    days = sorted([
        d.name.split("=")[1] for d in idx_dir.glob("date=*")
        if (d / f"symbol={sym_a}" / "running_trades.parquet").exists()
        and (d / f"symbol={sym_b}" / "running_trades.parquet").exists()
    ]) if idx_dir.exists() else []

    if days:
        selected = days[-max_days:] if max_days is not None else days
        frames, closes_a, closes_b = [], [], []
        for d in selected:
            for sym in (sym_a, sym_b):
                # stockbit running_trades arrives newest-first, so reverse for chronological replay
                rt = pl.read_parquet(idx_dir / f"date={d}" / f"symbol={sym}" / "running_trades.parquet").reverse()
                if rt.is_empty():
                    continue
                rg = rt.filter(pl.col("market_board") == "RG") if "market_board" in rt.columns else rt
                if not rg.is_empty():
                    (closes_a if sym == sym_a else closes_b).append(float(rg["price"][-1]))
                frames.append(pl.DataFrame({
                    "ts_ns": parse_idx_time_ns(rt["time"], d),
                    "sym": [sym] * len(rt),
                    "price": rt["price"].cast(pl.Float64),
                    "shares": (rt["lot"] * 100).cast(pl.Int64),
                    "board": rt["market_board"] if "market_board" in rt.columns else ["RG"] * len(rt),
                }))
        merged = pl.concat(frames).sort("ts_ns")
        evs = []
        for r in merged.iter_rows(named=True):
            ev = curb.MarketEvent(r["ts_ns"], r["sym"], curb.EventType.Trade, r["price"], r["shares"])
            ev.market_board = r["board"]
            evs.append(ev)
        n = min(len(closes_a), len(closes_b))
        return evs, np.array(closes_a[:n]), np.array(closes_b[:n]), f"local ({len(selected)}d ticks)"

    # colab fallback: 1h yahoo finance closes converted to trade events
    import yfinance as yf
    raw = yf.download([f"{sym_a}.JK", f"{sym_b}.JK"], period="60d", interval="1h", progress=False, auto_adjust=False)
    close = raw["Close"].dropna()
    vol = raw["Volume"].reindex(close.index).fillna(10_000)
    evs = []
    for ts, rc, rv in zip(close.index, close.itertuples(index=False), vol.itertuples(index=False)):
        t_ns = int(ts.timestamp()) * S
        for k, sym in enumerate((sym_a, sym_b)):
            ev = curb.MarketEvent(t_ns + k, sym, curb.EventType.Trade, float(rc[k]), max(100, int(rv[k])))
            ev.market_board = "RG"
            evs.append(ev)
    return evs, close[f"{sym_a}.JK"].to_numpy(dtype=np.float64), close[f"{sym_b}.JK"].to_numpy(dtype=np.float64), "yfinance 1h"


def load_idx_queue_snapshot(curb, root, symbol="HUMI"):
    # reconstruct live two-sided resting depth from order_queue.parquet at 14:30 wib
    idx_dir = root / "data" / "idx_data"
    if idx_dir.exists():
        days = sorted([
            d.name.split("=")[1] for d in idx_dir.glob("date=*")
            if (d / f"symbol={symbol}" / "order_queue.parquet").exists()
            and (d / f"symbol={symbol}" / "running_trades.parquet").exists()
        ])
        for d in reversed(days):
            oq = pl.read_parquet(idx_dir / f"date={d}" / f"symbol={symbol}" / "order_queue.parquet")
            if oq.is_empty():
                continue
            day0 = int(datetime.strptime(d, "%Y%m%d").replace(tzinfo=WIB).timestamp()) * S
            cut = day0 + (14 * 3600 + 30 * 60) * S
            snap = (
                oq.with_row_index("_seq")
                .with_columns(parse_idx_time_ns(oq["time"], d).alias("_ts"))
                .filter(pl.col("_ts") < cut)
                .sort(["_ts", "_seq"])
                .group_by("exchange_order_number", maintain_order=True).last()
                .filter(pl.col("status").is_in(["ORDER_STATUS_OPEN", "ORDER_STATUS_PARTIAL_MATCH", "ORDER_STATUS_AMEND"]) & (pl.col("open") > 0))
                .group_by("action_type", "price").agg(pl.col("open").sum().alias("lots"))
            )
            if snap.filter(pl.col("action_type") == "ACTION_TYPE_BUY").height >= 3 and snap.filter(pl.col("action_type") == "ACTION_TYPE_SELL").height >= 3:
                rt = pl.read_parquet(idx_dir / f"date={d}" / f"symbol={symbol}" / "running_trades.parquet").reverse()
                rt = rt.with_columns(parse_idx_time_ns(rt["time"], d).alias("ts_ns")).filter(pl.col("ts_ns") >= cut)
                if "market_board" in rt.columns:
                    rt = rt.filter(pl.col("market_board") == "RG")
                trades = [curb.MarketEvent(int(r["ts_ns"]), symbol, curb.EventType.Trade, float(r["price"]), int(r["lot"]) * 100) for r in rt.iter_rows(named=True)]
                return f"{d} 14:30 WIB", cut, snap, trades

    # colab fallback: deterministic two-sided idx book with heavy resting bid queue
    rng = np.random.default_rng(7)
    cut = 1_760_000_000 * S
    snap = pl.DataFrame({
        "action_type": ["ACTION_TYPE_BUY"] * 8 + ["ACTION_TYPE_SELL"] * 8,
        "price": [115.0 - i for i in range(8)] + [117.0 + i for i in range(8)],
        "lots": [14000, 4200, 6500, 7600, 9200, 11000, 2400, 900, 5200, 15400, 10900, 4800, 3200, 2900, 4100, 5000],
    })
    trades = [
        curb.MarketEvent(cut + (i + 1) * 30 * S, symbol, curb.EventType.Trade, 115.0 if i % 2 == 0 else 116.0, int(rng.integers(5, 45)) * 100)
        for i in range(40)
    ]
    return "SYNTHETIC L2", cut, snap, trades


def load_cme_mbo(root):
    # load raw databento level-3 mbo columns directly into contiguous numpy arrays
    cme_files = sorted((root / "data" / "btcusdt_mbo_raw").glob("*.parquet")) if (root / "data" / "btcusdt_mbo_raw").exists() else []
    if cme_files:
        df = pl.read_parquet(cme_files[0], columns=["ts_event", "action", "side", "price", "size", "order_id", "symbol"])
        ts = df["ts_event"].dt.epoch("ns").to_numpy().astype(np.int64, copy=False)
        px = df["price"].fill_null(0.0).to_numpy().astype(np.float64, copy=False)
        uniq = np.unique(px[px > 0])
        tick = float(np.min(np.diff(uniq)[np.diff(uniq) > 1e-9]))
        return {
            "symbol": str(df["symbol"][0]), "source": cme_files[0].name, "tick": tick, "ts": ts,
            # databento ts_event can have minor out-of-order bursts; cummax gives a monotonic searchsorted index
            "clock": np.maximum.accumulate(ts),
            "act": np.frombuffer("".join(df["action"].to_list()).encode("ascii"), dtype=np.uint8),
            "side": np.frombuffer("".join(df["side"].to_list()).encode("ascii"), dtype=np.uint8),
            "px": px, "sz": df["size"].to_numpy().astype(np.int64, copy=False),
            "oid": df["order_id"].to_numpy().astype(np.uint64, copy=False),
        }

    # colab fallback: 10-minute synthetic l3 stream with resting walls and aggressive trades
    rng = np.random.default_rng(11)
    t0, tick, mid, next_oid = 1_772_463_600 * S, 5.0, 67_500.0, 1
    ts, act, side, px, sz, oid, live = [], [], [], [], [], [], {}
    for sec in range(600):
        t = t0 + sec * S
        mid += float(rng.choice([-1, 0, 1], p=[0.28, 0.44, 0.28])) * tick
        for _ in range(12):
            is_bid = bool(rng.random() < 0.5)
            lvl = int(rng.integers(1, 20))
            p = mid - lvl * tick if is_bid else mid + lvl * tick
            q = int(rng.integers(25, 120)) if lvl in (4, 11) else int(rng.integers(1, 14))
            sc = ord("B") if is_bid else ord("A")
            ts.append(t); act.append(ord("A")); side.append(sc); px.append(p); sz.append(q); oid.append(next_oid)
            live[next_oid] = (sc, p); next_oid += 1
        for k in list(live)[:6]:
            sc, p = live.pop(k)
            ts.append(t + 100); act.append(ord("C")); side.append(sc); px.append(p); sz.append(0); oid.append(k)
        for k in range(int(rng.integers(1, 3))):
            sc = ord("B") if rng.random() < 0.5 else ord("A")
            ts.append(t + 500 + k); act.append(ord("T")); side.append(sc)
            px.append(mid + (tick if sc == ord("B") else -tick)); sz.append(int(rng.integers(1, 18))); oid.append(0)
    ts_a = np.asarray(ts, dtype=np.int64)
    return {
        "symbol": "BTC.c.0 (SYNTH)", "source": "synthetic", "tick": tick, "ts": ts_a,
        "clock": np.maximum.accumulate(ts_a), "act": np.asarray(act, dtype=np.uint8),
        "side": np.asarray(side, dtype=np.uint8), "px": np.asarray(px, dtype=np.float64),
        "sz": np.asarray(sz, dtype=np.int64), "oid": np.asarray(oid, dtype=np.uint64),
    }


def write_compact_mmap_tape(curb, root, out_path, symbol="HUMI"):
    # pack real idx running_trades into 64-byte CompactMarketEvent binary records when local data exists
    idx_dir = root / "data" / "idx_data"
    days = sorted([
        d.name.split("=")[1] for d in idx_dir.glob("date=*")
        if (d / f"symbol={symbol}" / "running_trades.parquet").exists()
    ]) if idx_dir.exists() else []

    if days:
        rows = []
        last_b = last_a = None
        for d in days[-5:]:
            rt = pl.read_parquet(idx_dir / f"date={d}" / f"symbol={symbol}" / "running_trades.parquet").reverse()
            if "market_board" in rt.columns:
                rt = rt.filter(pl.col("market_board") == "RG")
            if rt.is_empty():
                continue
            ts = parse_idx_time_ns(rt["time"], d).to_numpy()
            px = rt["price"].to_numpy().astype(np.int32)
            sh = (rt["lot"].to_numpy() * 100).astype(np.uint32)
            is_buy = (rt["action"].to_numpy() == "buy") if "action" in rt.columns else np.ones(len(px), dtype=bool)
            for t, p, q, b in zip(ts, px, sh, is_buy):
                t, p, q, b = int(t), int(p), int(q), bool(b)
                bp, ap = (p - 1, p) if b else (p, p + 1)
                if last_b is not None and last_b != bp:
                    rows.append((t - 4, last_b, 0, curb.CompactAction.Cancel.value, curb.CompactSide.Buy.value))
                if last_a is not None and last_a != ap:
                    rows.append((t - 3, last_a, 0, curb.CompactAction.Cancel.value, curb.CompactSide.Sell.value))
                rows.append((t - 2, bp, max(100, q * (3 if b else 1)), curb.CompactAction.Modify.value, curb.CompactSide.Buy.value))
                rows.append((t - 1, ap, max(100, q * (1 if b else 3)), curb.CompactAction.Modify.value, curb.CompactSide.Sell.value))
                rows.append((t, p, q, curb.CompactAction.Trade.value, curb.CompactSide.Buy.value if b else curb.CompactSide.Sell.value))
                last_b, last_a = bp, ap
        if rows:
            arr = np.asarray(rows, dtype=np.int64)
            arr = arr[np.argsort(arr[:, 0], kind="stable")]
            recs = np.zeros(len(arr), dtype=COMPACT_DTYPE)
            recs["timestamp_ns"] = arr[:, 0]
            recs["order_id"] = np.arange(1, len(arr) + 1, dtype=np.uint64)
            recs["price_ticks"] = arr[:, 1].astype(np.int32)
            recs["quantity"] = arr[:, 2].astype(np.uint32)
            recs["action"] = arr[:, 3].astype(np.uint8)
            recs["side"] = arr[:, 4].astype(np.uint8)
            recs["board"] = curb.CompactBoard.Regular.value
            recs.tofile(out_path)
            lo, hi = int(recs["price_ticks"].min()) - 20, int(recs["price_ticks"].max()) + 20
            return {"source": f"local {symbol} ({min(len(days), 5)}d)", "min_tick": lo, "max_tick": hi, "n": len(recs), "use_idx": True}

    # colab fallback: 60k-event regime-shifting tape inside flat orderbook bounds
    n = 60_000
    rng = np.random.default_rng(42)
    idx_arr = np.arange(n)
    regime = (idx_arr // 250) % 4
    base_px = np.where(regime == 0, 1000, np.where(regime == 1, 1055, np.where(regime == 2, 1110, 965)))
    px_ticks = (base_px + (15.0 * np.sin(idx_arr / 45.0)).astype(np.int32) + rng.integers(-3, 4, size=n)).astype(np.int32)
    mod3, bull = idx_arr % 3, (regime == 0) | (regime == 1)

    recs = np.zeros(n, dtype=COMPACT_DTYPE)
    recs["timestamp_ns"] = 1_740_000_000 * S + idx_arr.astype(np.int64) * S
    recs["order_id"] = 10_000 + idx_arr.astype(np.uint64)
    recs["action"] = np.where(mod3 < 2, curb.CompactAction.Modify.value, curb.CompactAction.Trade.value)
    recs["side"] = np.where(mod3 == 0, curb.CompactSide.Buy.value,
                            np.where(mod3 == 1, curb.CompactSide.Sell.value,
                                     np.where(bull, curb.CompactSide.Buy.value, curb.CompactSide.Sell.value)))
    recs["price_ticks"] = np.where(mod3 == 1, px_ticks + 4, px_ticks)
    recs["quantity"] = np.where(mod3 == 0, np.where(bull, 4200, 600),
                                np.where(mod3 == 1, np.where(bull, 600, 4200), 1500)).astype(np.uint32)
    recs["board"] = curb.CompactBoard.Regular.value
    recs.tofile(out_path)
    return {"source": "synthetic 60k tape", "min_tick": 800, "max_tick": 1300, "n": n, "use_idx": False}


# notebook-only dark monospace styling and interactive replay helpers
BG = "#09090B"
GRID = "#1E1E26"
ENVELOPE = "#8E96A4"
WHITE = "#F4F4F0"
STEEL = "#2B4C7E"
ICE = "#D8E4F8"
MUTED_LINE = "#2E323D"


def apply_theme():
    plt.rcParams.update({
        "font.family": "monospace",
        "font.monospace": ["IBM Plex Mono", "DejaVu Sans Mono"],
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "savefig.facecolor": BG,
    })


def style_axis(ax, show_ticks: bool = True):
    # strip spines and tick marks so data strokes carry the frame
    for spine in ax.spines.values():
        spine.set_visible(False)
    if show_ticks:
        ax.tick_params(length=0, colors=ENVELOPE, labelsize=7.5, pad=6)
    else:
        ax.tick_params(length=0, labelbottom=False, labelleft=False)
    ax.grid(True, color=GRID, linewidth=0.5, alpha=0.45)
    ax.set_axisbelow(True)


def new_canvas(figsize=(8.6, 4.0), rect=(0.08, 0.12, 0.80, 0.80), show_ticks: bool = True):
    apply_theme()
    fig = plt.figure(figsize=figsize, dpi=140, facecolor=BG)
    ax = fig.add_axes(list(rect), facecolor=BG)
    style_axis(ax, show_ticks=show_ticks)
    return fig, ax


def add_tag(ax, text: str, x: float = 0.012, y: float = 0.975):
    ax.text(x, y, text, transform=ax.transAxes, ha="left", va="top", fontsize=7.5, color=ENVELOPE, zorder=6)


def pad_ylim_top(ax, frac: float = 0.16):
    y0, y1 = ax.get_ylim()
    span = y1 - y0 if y1 > y0 else 1.0
    ax.set_ylim(y0, y1 + span * frac)


def place_end_labels(ax, x_end: float, items, min_gap_frac: float = 0.08):
    y0, y1 = ax.get_ylim()
    gap = (y1 - y0) * min_gap_frac
    placed = []
    for text, y, color in sorted(items, key=lambda t: t[1]):
        yy = y if not placed or (y - placed[-1] >= gap) else placed[-1] + gap
        placed.append(yy)
        ax.annotate(
            text, (x_end, yy), xytext=(6, 0), textcoords="offset points",
            va="center", ha="left", fontsize=7.5, color=color,
        )


def _scale_currency(arr: np.ndarray):
    peak = float(np.max(np.abs(arr))) if len(arr) else 0.0
    if peak >= 1e6:
        return arr / 1e6, "M"
    if peak >= 1e3:
        return arr / 1e3, "K"
    return arr, ""


def animate_strategy(
    result,
    price_ts: np.ndarray,
    prices: np.ndarray,
    symbol=None,
    n_frames: int = 55,
    interval_ms: int = 110,
    title: str = "STRATEGY REPLAY",
):
    from matplotlib.animation import FuncAnimation

    apply_theme()
    p_ts = np.asarray(price_ts, dtype=np.int64)
    p_val = np.asarray(prices, dtype=np.float64)
    eq_ts = np.asarray(result.timestamps, dtype=np.int64)
    eq_val = np.asarray(result.equity_curve, dtype=np.float64)

    # guard against empty inputs so callers never hit index errors
    if len(p_ts) == 0 or len(p_val) == 0 or len(p_ts) != len(p_val) or len(eq_ts) == 0 or len(eq_val) == 0:
        fig, ax = new_canvas(figsize=(8.8, 4.8), rect=(0.08, 0.12, 0.86, 0.80))
        add_tag(ax, f"{title}  (NO DATA)")
        anim = FuncAnimation(fig, lambda _: (), frames=1, interval=interval_ms, blit=False)
        return fig, anim

    n_frames = max(1, int(n_frames))
    grid_ts = np.linspace(p_ts[0], p_ts[-1], max(120, n_frames * 4), dtype=np.int64)
    p_grid = p_val[np.clip(np.searchsorted(p_ts, grid_ts, side="right") - 1, 0, len(p_val) - 1)]
    eq_grid = eq_val[np.clip(np.searchsorted(eq_ts, grid_ts, side="right") - 1, 0, len(eq_val) - 1)]
    eq_scaled, unit = _scale_currency(eq_grid)
    xg = np.arange(len(grid_ts), dtype=np.float64)

    buys_x, buys_y, sells_x, sells_y = [], [], [], []
    for f in result.fills:
        if symbol is not None and f.symbol != symbol:
            continue
        xi = float(np.clip(np.searchsorted(grid_ts, f.timestamp_ns, side="left"), 0, len(xg) - 1))
        if f.side.name == "Buy":
            buys_x.append(xi)
            buys_y.append(float(f.price))
        else:
            sells_x.append(xi)
            sells_y.append(float(f.price))
    buys_x = np.asarray(buys_x, dtype=np.float64)
    buys_y = np.asarray(buys_y, dtype=np.float64)
    sells_x = np.asarray(sells_x, dtype=np.float64)
    sells_y = np.asarray(sells_y, dtype=np.float64)

    fig = plt.figure(figsize=(8.8, 4.8), dpi=120, facecolor=BG)
    ax_p = fig.add_axes([0.08, 0.48, 0.86, 0.44], facecolor=BG)
    ax_e = fig.add_axes([0.08, 0.10, 0.86, 0.31], facecolor=BG, sharex=ax_p)
    style_axis(ax_p)
    style_axis(ax_e)
    ax_p.tick_params(labelbottom=False)

    ax_p.plot(xg, p_grid, color=GRID, linewidth=0.8, zorder=1)
    ax_e.plot(xg, eq_scaled, color=GRID, linewidth=0.8, zorder=1)
    ax_e.axhline(eq_scaled[0], color=MUTED_LINE, linestyle=":", linewidth=0.7, zorder=1)

    line_p, = ax_p.plot([], [], color=ICE, linewidth=1.2, zorder=3)
    line_e, = ax_e.plot([], [], color=WHITE, linewidth=1.25, zorder=3)
    sc_buy = ax_p.scatter([], [], marker="^", s=34, color=WHITE, zorder=5)
    sc_sell = ax_p.scatter([], [], marker="v", s=34, color=STEEL, edgecolors=ICE, linewidths=0.6, zorder=5)
    head_e = ax_e.scatter([], [], s=28, color=WHITE, zorder=5)

    p_lo, p_hi = float(p_grid.min()), float(p_grid.max())
    p_pad = max(1.0, (p_hi - p_lo) * 0.18)
    ax_p.set_ylim(p_lo - p_pad * 0.4, p_hi + p_pad)
    e_lo, e_hi = float(eq_scaled.min()), float(eq_scaled.max())
    e_pad = max(0.05, (e_hi - e_lo) * 0.22)
    ax_e.set_ylim(e_lo - e_pad * 0.5, e_hi + e_pad)
    ax_p.set_xlim(0, max(1.0, float(xg[-1])))

    tag_p = ax_p.text(0.012, 0.96, "", transform=ax_p.transAxes, ha="left", va="top", fontsize=7.5, color=ENVELOPE, zorder=6)
    tag_e = ax_e.text(0.012, 0.95, "", transform=ax_e.transAxes, ha="left", va="top", fontsize=7.5, color=ENVELOPE, zorder=6)

    frame_ends = np.linspace(min(4, len(xg)), len(xg), n_frames, dtype=int)

    def _update(k):
        end = int(frame_ends[k])
        line_p.set_data(xg[:end], p_grid[:end])
        line_e.set_data(xg[:end], eq_scaled[:end])
        head_e.set_offsets([[xg[end - 1], eq_scaled[end - 1]]])

        bm = buys_x < end
        sm = sells_x < end
        sc_buy.set_offsets(np.column_stack([buys_x[bm], buys_y[bm]]) if bm.any() else np.empty((0, 2)))
        sc_sell.set_offsets(np.column_stack([sells_x[sm], sells_y[sm]]) if sm.any() else np.empty((0, 2)))

        pnl = eq_scaled[end - 1] - eq_scaled[0]
        tag_p.set_text(f"{title}  PX {p_grid[end - 1]:,.1f}  BUY={int(bm.sum())}  SELL={int(sm.sum())}")
        tag_e.set_text(f"EQUITY {eq_scaled[end - 1]:,.2f}{unit}  PNL {pnl:+,.2f}{unit}")
        return line_p, line_e, sc_buy, sc_sell, head_e, tag_p, tag_e

    anim = FuncAnimation(fig, _update, frames=len(frame_ends), interval=interval_ms, blit=False)
    return fig, anim


def animate_orderbook(
    levels: np.ndarray,
    bid_depth: np.ndarray,
    ask_depth: np.ndarray,
    mids: np.ndarray,
    snap_x: np.ndarray,
    trade_x=None,
    trade_px=None,
    trade_sz=None,
    n_frames: int = 55,
    interval_ms: int = 120,
    title: str = "L3 ORDERBOOK REPLAY",
):
    from matplotlib.animation import FuncAnimation

    apply_theme()
    lv = np.asarray(levels, dtype=np.float64)
    bd = np.asarray(bid_depth, dtype=np.float64)
    ad = np.asarray(ask_depth, dtype=np.float64)
    ms = np.asarray(mids, dtype=np.float64)
    sx = np.asarray(snap_x, dtype=np.float64)

    # guard against empty or mismatched depth matrices before indexing
    if (
        len(lv) == 0 or bd.ndim != 2 or ad.ndim != 2 or bd.shape != ad.shape
        or bd.shape[0] != len(lv) or bd.shape[1] == 0
        or len(ms) < bd.shape[1] or len(sx) < bd.shape[1]
    ):
        fig, ax = new_canvas(figsize=(9.4, 4.3), rect=(0.07, 0.12, 0.88, 0.80))
        add_tag(ax, f"{title}  (NO DATA)")
        anim = FuncAnimation(fig, lambda _: (), frames=1, interval=interval_ms, blit=False)
        return fig, anim

    tk = float(np.median(np.diff(lv))) if len(lv) > 1 else 1.0
    n_frames = max(1, int(n_frames))
    frame_idx = np.linspace(0, bd.shape[1] - 1, n_frames, dtype=int)
    vmax = max(1.0, float(np.percentile(np.maximum(bd, ad), 99.0)) * 1.15)

    fig = plt.figure(figsize=(9.4, 4.3), dpi=120, facecolor=BG)
    ax_bk = fig.add_axes([0.07, 0.12, 0.30, 0.80], facecolor=BG)
    ax_ts = fig.add_axes([0.43, 0.12, 0.52, 0.80], facecolor=BG)
    style_axis(ax_bk)
    style_axis(ax_ts)

    init_mid = float(ms[frame_idx[0]]) if np.isfinite(ms[frame_idx[0]]) else 0.5 * float(lv[0] + lv[-1])
    bars_bid = ax_bk.barh(lv, bd[:, frame_idx[0]], height=tk * 0.78, color=ICE, alpha=0.88, zorder=3)
    bars_ask = ax_bk.barh(lv, ad[:, frame_idx[0]], height=tk * 0.78, color=STEEL, alpha=0.95, zorder=3)
    mid_hline = ax_bk.axhline(init_mid, color=WHITE, linestyle=":", linewidth=0.9, zorder=4)
    ax_bk.set_xlim(0, vmax)
    y_lo, y_hi = (float(lv[0]), float(lv[-1])) if len(lv) > 1 else (float(lv[0]) - tk, float(lv[0]) + tk)
    ax_bk.set_ylim(y_lo, y_hi)

    ax_ts.plot(sx, ms[:len(sx)], color=GRID, linewidth=0.8, zorder=1)
    line_mid, = ax_ts.plot([], [], color=WHITE, linewidth=1.25, zorder=3)
    sc_tr = ax_ts.scatter([], [], s=[], color=ICE, alpha=0.65, linewidths=0, zorder=4)
    ax_ts.set_xlim(float(sx[0]), float(sx[-1]) if sx[-1] > sx[0] else float(sx[0]) + 1.0)
    ax_ts.set_ylim(y_lo, y_hi)

    tag_bk = ax_bk.text(0.03, 0.97, "", transform=ax_bk.transAxes, ha="left", va="top", fontsize=7.5, color=ENVELOPE, zorder=6)
    tag_ts = ax_ts.text(0.02, 0.97, "", transform=ax_ts.transAxes, ha="left", va="top", fontsize=7.5, color=ENVELOPE, zorder=6)

    tx = np.asarray(trade_x, dtype=np.float64) if trade_x is not None else np.empty(0)
    tp = np.asarray(trade_px, dtype=np.float64) if trade_px is not None else np.empty(0)
    tsz = np.asarray(trade_sz, dtype=np.float64) if trade_sz is not None else np.empty(0)

    def _update(k):
        ci = int(frame_idx[k])
        b_col, a_col = bd[:, ci], ad[:, ci]
        for bar, w in zip(bars_bid, b_col):
            bar.set_width(float(w))
        for bar, w in zip(bars_ask, a_col):
            bar.set_width(float(w))

        cur_mid = ms[ci]
        if np.isfinite(cur_mid):
            mid_hline.set_ydata([cur_mid, cur_mid])
            ax_bk.set_ylim(cur_mid - 16 * tk, cur_mid + 16 * tk)

        line_mid.set_data(sx[:ci + 1], ms[:ci + 1])
        if len(tx) > 0 and len(tp) == len(tx) and len(tsz) == len(tx):
            mask = tx <= sx[ci]
            if mask.any():
                sc_tr.set_offsets(np.column_stack([tx[mask], tp[mask]]))
                sc_tr.set_sizes(3.0 + 4.5 * np.sqrt(np.maximum(0.0, tsz[mask])))
            else:
                sc_tr.set_offsets(np.empty((0, 2)))

        tag_bk.set_text(f"BOOK  t={sx[ci]:.0f}s  ICE=BID STEEL=ASK")
        tag_ts.set_text(f"{title}  MID={cur_mid:,.1f}" if np.isfinite(cur_mid) else title)
        return list(bars_bid) + list(bars_ask) + [mid_hline, line_mid, sc_tr, tag_bk, tag_ts]

    anim = FuncAnimation(fig, _update, frames=len(frame_idx), interval=interval_ms, blit=False)
    return fig, anim
