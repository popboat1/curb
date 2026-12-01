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

# shared dark monospace palette for custom notebook charts
BG = "#09090B"
GRID = "#1E1E26"
ENVELOPE = "#8E96A4"
WHITE = "#F4F4F0"
STEEL = "#2B4C7E"
ICE = "#D8E4F8"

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


def apply_theme():
    plt.rcParams.update({
        "font.family": "monospace",
        "font.monospace": ["IBM Plex Mono", "DejaVu Sans Mono"],
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "savefig.facecolor": BG,
    })


def style_axis(ax, show_ticks: bool = True):
    for spine in ax.spines.values():
        spine.set_visible(False)
    if show_ticks:
        ax.tick_params(length=0, colors=ENVELOPE, labelsize=7.5, pad=6)
    else:
        ax.tick_params(length=0, labelbottom=False, labelleft=False)
    ax.grid(True, color=GRID, linewidth=0.5, alpha=0.45)
    ax.set_axisbelow(True)


def new_canvas(figsize=(8.6, 3.8), rect=(0.08, 0.12, 0.76, 0.80), show_ticks: bool = True):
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


def load_1m_bars(root, symbol="BNBR", max_rows=2000):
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
    close = np.round(120.0 * np.exp(np.cumsum(rng.normal(0.0, 0.004, n)))).clip(50, 199)
    df = pl.DataFrame({
        "timestamp": t0 + np.arange(n, dtype=np.int64) * 60 * S,
        "symbol": [symbol] * n,
        "open": np.roll(close, 1),
        "high": close + rng.integers(0, 3, n),
        "low": np.maximum(50.0, close - rng.integers(0, 3, n)),
        "close": close.astype(np.float64),
        "volume": rng.integers(500, 15_000, n).astype(np.float64),
    })
    return df, "synthetic fallback"


def load_pair_ticks(curb, root, sym_a="HUMI", sym_b="GTSI", max_days=None):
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
        return {
            "symbol": str(df["symbol"][0]), "source": cme_files[0].name, "ts": ts,
            "act": np.frombuffer("".join(df["action"].to_list()).encode("ascii"), dtype=np.uint8),
            "side": np.frombuffer("".join(df["side"].to_list()).encode("ascii"), dtype=np.uint8),
            "px": px, "sz": df["size"].to_numpy().astype(np.int64, copy=False),
            "oid": df["order_id"].to_numpy().astype(np.uint64, copy=False),
        }

    # colab fallback: compact synthetic l3 stream with resting walls and aggressive trades
    rng = np.random.default_rng(11)
    t0, tick, mid, next_oid = 1_772_463_600 * S, 5.0, 67_500.0, 1
    ts, act, side, px, sz, oid, live = [], [], [], [], [], [], {}
    for sec in range(300):
        t = t0 + sec * S
        mid += float(rng.choice([-1, 0, 1], p=[0.28, 0.44, 0.28])) * tick
        for _ in range(10):
            is_bid = bool(rng.random() < 0.5)
            lvl = int(rng.integers(1, 15))
            p = mid - lvl * tick if is_bid else mid + lvl * tick
            sc = ord("B") if is_bid else ord("A")
            ts.append(t); act.append(ord("A")); side.append(sc); px.append(p); sz.append(int(rng.integers(1, 40))); oid.append(next_oid)
            live[next_oid] = (sc, p); next_oid += 1
        for k in list(live)[:5]:
            sc, p = live.pop(k)
            ts.append(t + 100); act.append(ord("C")); side.append(sc); px.append(p); sz.append(0); oid.append(k)
        sc = ord("B") if rng.random() < 0.5 else ord("A")
        ts.append(t + 500); act.append(ord("T")); side.append(sc)
        px.append(mid + (tick if sc == ord("B") else -tick)); sz.append(int(rng.integers(1, 15))); oid.append(0)
    return {
        "symbol": "BTC.c.0 (SYNTH)", "source": "synthetic",
        "ts": np.asarray(ts, dtype=np.int64), "act": np.asarray(act, dtype=np.uint8),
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
