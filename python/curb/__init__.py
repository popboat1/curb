try:
    from . import curb_py as _curb_py
    from .curb_py import *
except ImportError:
    import curb_py as _curb_py
    from curb_py import *

from .plotting import (
    plot_drawdown,
    plot_equity,
    plot_monte_carlo,
    plot_tearsheet,
)


def _extract_col(df, name):
    col = df[name]
    if hasattr(col, "to_list"):
        return col.to_list()
    if hasattr(col, "tolist"):
        return col.tolist()
    return list(col)


def bars_from_df(df, symbol=None, features=None):
    # duck-type polars, pandas, or plain dict into MarketEvent bars without extra deps
    cols = set(df.columns) if hasattr(df, "columns") else set(df.keys())
    ts_col = "timestamp_ns" if "timestamp_ns" in cols else "timestamp"
    if ts_col not in cols:
        raise KeyError("bars_from_df requires a 'timestamp_ns' or 'timestamp' column")

    ts = _extract_col(df, ts_col)
    n = len(ts)
    if symbol is not None:
        syms = [str(symbol)] * n
    elif "symbol" in cols:
        syms = [str(s) for s in _extract_col(df, "symbol")]
    else:
        raise ValueError("bars_from_df requires a symbol argument or a 'symbol' column")

    closes = _extract_col(df, "close")
    opens = _extract_col(df, "open") if "open" in cols else closes
    highs = _extract_col(df, "high") if "high" in cols else closes
    lows = _extract_col(df, "low") if "low" in cols else closes
    vols = _extract_col(df, "volume") if "volume" in cols else [0] * n
    if features is not None and len(features) != n:
        raise ValueError(f"features length ({len(features)}) must match rows ({n})")

    events = []
    for i in range(n):
        t = ts[i]
        t_ns = int(t.value) if hasattr(t, "value") else int(t)
        c = float(closes[i])
        v = int(vols[i])
        ev = MarketEvent(t_ns, syms[i], EventType.Bar, c, v)
        ev.open, ev.high, ev.low, ev.close, ev.volume = float(opens[i]), float(highs[i]), float(lows[i]), c, v
        if features is not None:
            ev.features = [float(x) for x in features[i]]
        events.append(ev)
    return events


__all__ = sorted(
    [name for name in dir(_curb_py) if not name.startswith("_")]
    + [
        "bars_from_df",
        "plot_equity",
        "plot_drawdown",
        "plot_monte_carlo",
        "plot_tearsheet",
    ]
)
