from pathlib import Path
from typing import Optional, Union

import numpy as np

# dark monospace palette scoped to plt.rc_context so caller rcParams stay untouched
_BG = "#09090B"
_GRID = "#1E1E26"
_ENVELOPE = "#8E96A4"
_WHITE = "#F4F4F0"
_STEEL = "#2B4C7E"
_ICE = "#D8E4F8"
_MUTED_LINE = "#2E323D"

_RC_THEME = {
    "font.family": "monospace",
    "font.monospace": ["IBM Plex Mono", "DejaVu Sans Mono"],
    "figure.facecolor": _BG,
    "axes.facecolor": _BG,
    "savefig.facecolor": _BG,
}


def _style_axis(ax, show_ticks: bool = True):
    # strip spines and tick marks so data strokes carry the frame
    for spine in ax.spines.values():
        spine.set_visible(False)
    if show_ticks:
        ax.tick_params(length=0, colors=_ENVELOPE, labelsize=7.5, pad=6)
    else:
        ax.tick_params(length=0, labelbottom=False, labelleft=False)
    ax.grid(True, color=_GRID, linewidth=0.5, alpha=0.45)
    ax.set_axisbelow(True)


def _new_canvas(plt, figsize=(8.6, 4.0), rect=(0.08, 0.12, 0.80, 0.80), show_ticks: bool = True):
    fig = plt.figure(figsize=figsize, dpi=140, facecolor=_BG)
    ax = fig.add_axes(list(rect), facecolor=_BG)
    _style_axis(ax, show_ticks=show_ticks)
    return fig, ax


def _add_tag(ax, text: str, x: float = 0.012, y: float = 0.975):
    # quiet top-left label instead of a loud title bar
    ax.text(x, y, text, transform=ax.transAxes, ha="left", va="top", fontsize=7.5, color=_ENVELOPE, zorder=6)


def _pad_ylim_top(ax, frac: float = 0.16):
    # push ceiling slightly up so top-left metadata tag never collides with the line
    y0, y1 = ax.get_ylim()
    span = y1 - y0 if y1 > y0 else 1.0
    ax.set_ylim(y0, y1 + span * frac)


def _place_end_labels(ax, x_end: float, items, min_gap_frac: float = 0.08):
    # stack direct right-margin labels vertically so close curves never overlap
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


def _downsample_indices(n: int, max_points: int = 900) -> np.ndarray:
    # decimate dense tick series for fast rendering while always keeping the final tick
    if n <= max_points:
        return np.arange(n, dtype=np.int64)
    step = max(1, n // max_points)
    idx = np.arange(0, n, step, dtype=np.int64)
    if idx[-1] != n - 1:
        idx = np.append(idx, n - 1)
    return idx


def _scale_currency(arr: np.ndarray):
    # scale large balances into millions or thousands so y-axis stays compact
    peak = float(np.max(np.abs(arr))) if len(arr) else 0.0
    if peak >= 1e6:
        return arr / 1e6, "M"
    if peak >= 1e3:
        return arr / 1e3, "K"
    return arr, ""


def plot_equity(result, ax=None, title: str = "EQUITY & REALIZED BALANCE"):
    import matplotlib.pyplot as plt

    with plt.rc_context(_RC_THEME):
        if ax is None:
            fig, ax = _new_canvas(plt, figsize=(9.2, 3.8), rect=(0.08, 0.12, 0.78, 0.80))
        else:
            fig = ax.figure
            _style_axis(ax)

        eq = np.asarray(result.equity_curve, dtype=np.float64)
        bal = np.asarray(result.balance_curve, dtype=np.float64)
        if len(eq) == 0:
            _add_tag(ax, f"{title}  (NO DATA)")
            return fig, ax

        idx = _downsample_indices(len(eq))
        eq_s, unit = _scale_currency(eq[idx])
        x = np.arange(len(idx), dtype=np.float64)

        ax.axhline(eq_s[0], color=_MUTED_LINE, linestyle=":", linewidth=0.7, zorder=1)
        ax.plot(x, eq_s, color=_WHITE, linewidth=1.25, solid_capstyle="round", zorder=4)
        labels = [(f"equity {eq_s[-1]:,.2f}{unit}", float(eq_s[-1]), _WHITE)]

        if len(bal) == len(eq):
            bal_s = bal[idx] / (1e6 if unit == "M" else 1e3 if unit == "K" else 1.0)
            ax.plot(x, bal_s, color=_STEEL, linestyle="--", linewidth=1.0, alpha=0.9, zorder=3)
            labels.append((f"balance {bal_s[-1]:,.2f}{unit}", float(bal_s[-1]), _ICE))

        ax.scatter([x[-1]], [eq_s[-1]], s=28, color=_WHITE, linewidths=0, zorder=5)
        _pad_ylim_top(ax, 0.16)
        _place_end_labels(ax, x[-1], labels)
        _add_tag(ax, f"{title}  ({unit})" if unit else title)
        return fig, ax


def plot_drawdown(result, ax=None, title: str = "UNDERWATER DRAWDOWN (%)"):
    import matplotlib.pyplot as plt

    with plt.rc_context(_RC_THEME):
        if ax is None:
            fig, ax = _new_canvas(plt, figsize=(9.2, 2.8), rect=(0.08, 0.15, 0.78, 0.76))
        else:
            fig = ax.figure
            _style_axis(ax)

        eq = np.asarray(result.equity_curve, dtype=np.float64)
        if len(eq) == 0:
            _add_tag(ax, f"{title}  (NO DATA)")
            return fig, ax

        peaks = np.maximum.accumulate(eq)
        dd_pct = np.where(peaks > 0.0, (eq - peaks) / peaks * 100.0, 0.0)

        # preserve the exact worst trough index even after decimation
        worst_raw = int(np.argmin(dd_pct))
        idx = np.unique(np.append(_downsample_indices(len(eq)), worst_raw))
        y_dd = dd_pct[idx]
        x = np.arange(len(idx), dtype=np.float64)

        ax.axhline(0.0, color=_MUTED_LINE, linestyle=":", linewidth=0.7, zorder=1)
        ax.fill_between(x, y_dd, 0.0, color=_STEEL, alpha=0.45, zorder=2)
        ax.plot(x, y_dd, color=_ICE, linewidth=1.0, zorder=3)

        wi = int(np.argmin(y_dd))
        wv = float(y_dd[wi])
        ax.scatter([x[wi]], [wv], s=26, color=_WHITE, linewidths=0, zorder=4)
        ax.annotate(
            f"{wv:.2f}%", (x[wi], wv), xytext=(6, -2), textcoords="offset points",
            ha="left", va="top", fontsize=7.5, color=_ICE,
        )
        ax.set_ylim(min(-0.5, wv * 1.28), max(0.3, abs(wv) * 0.22))
        _add_tag(ax, title)
        return fig, ax


def plot_monte_carlo(
    mc_result,
    ax=None,
    max_sample_paths: int = 400,
    title: str = "MONTE CARLO FAN",
    show_end_labels: bool = True,
    result=None,
):
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    with plt.rc_context(_RC_THEME):
        if ax is None:
            fig, ax = _new_canvas(plt, figsize=(9.2, 4.0), rect=(0.08, 0.12, 0.78, 0.80))
        else:
            fig = ax.figure
            _style_axis(ax)

        bands = mc_result.percentile_bands
        p05 = np.asarray(bands.p05, dtype=np.float64)
        p50 = np.asarray(bands.p50, dtype=np.float64)
        p95 = np.asarray(bands.p95, dtype=np.float64)
        if len(p50) == 0:
            _add_tag(ax, f"{title}  (NO PATHS)")
            return fig, ax

        p50_s, unit = _scale_currency(p50)
        div = 1e6 if unit == "M" else 1e3 if unit == "K" else 1.0
        x = np.arange(len(p50_s), dtype=np.float64)

        best_s = p95 / div
        worst_s = p05 / div

        # draw faint background path cloud and isolate exact best and worst simulated paths
        n_total = int(mc_result.num_paths)
        n_steps = int(mc_result.num_steps)
        raw_paths = np.asarray(mc_result.paths, dtype=np.float64)
        if n_total > 0 and n_steps == len(x) and raw_paths.size == n_total * n_steps:
            paths_2d = raw_paths.reshape(n_total, n_steps) / div
            sub = paths_2d[:min(n_total, max_sample_paths)]
            segs = np.stack([np.broadcast_to(x, sub.shape), sub], axis=-1)
            ax.add_collection(LineCollection(segs, colors="#7E93B0", alpha=0.03, linewidths=0.40, zorder=2))
            best_s = paths_2d[int(np.argmax(paths_2d[:, -1]))]
            worst_s = paths_2d[int(np.argmin(paths_2d[:, -1]))]

        # overlay realized trade-step equity curve when result is supplied, else median
        main_s = p50_s
        main_lbl = "median"
        if result is not None and len(getattr(result, "trades", ())) + 1 == len(x):
            pnls = np.fromiter((t.pnl for t in result.trades), dtype=np.float64, count=len(result.trades))
            realized = float(p50[0]) + np.concatenate(([0.0], np.cumsum(pnls)))
            main_s = realized / div
            main_lbl = "equity"

        ax.axhline(float(p50_s[0]), color=_MUTED_LINE, linestyle=":", linewidth=0.7, zorder=1)
        ax.plot(x, best_s, color=_ICE, linewidth=1.15, alpha=0.92, zorder=3)
        ax.plot(x, worst_s, color=_ENVELOPE, linestyle=(0, (3.0, 2.0)), linewidth=1.1, alpha=0.90, zorder=3)
        ax.plot(x, main_s, color=_WHITE, linewidth=1.7, solid_capstyle="round", zorder=4)
        ax.scatter([x[-1]], [main_s[-1]], s=30, color=_WHITE, linewidths=0, zorder=5)

        lo = float(min(worst_s.min(), main_s.min()))
        hi = float(max(best_s.max(), main_s.max()))
        span = max(hi - lo, 0.2)
        ax.set_ylim(lo - span * 0.14, hi + span * 0.24)
        ax.set_xlim(-0.5, max(1.0, float(x[-1])) * 1.03)

        if show_end_labels:
            _place_end_labels(ax, x[-1], [
                (f"best {best_s[-1]:,.2f}{unit}", float(best_s[-1]), _ICE),
                (f"{main_lbl} {main_s[-1]:,.2f}{unit}", float(main_s[-1]), _WHITE),
                (f"worst {worst_s[-1]:,.2f}{unit}", float(worst_s[-1]), _ENVELOPE),
            ])
        _add_tag(
            ax,
            f"{title}  {mc_result.num_paths:,} PATHS  P95 DD {mc_result.drawdown_p95 * 100:.2f}%  "
            f"RUIN {mc_result.ruin_probability * 100:.1f}%",
        )
        return fig, ax


def plot_tearsheet(
    result,
    mc_result=None,
    save_path: Optional[Union[str, Path]] = None,
    title: str = "CURB TEARSHEET",
):
    import matplotlib.pyplot as plt

    with plt.rc_context(_RC_THEME):
        m = result.metrics
        header = (
            f"{title}  NET {m.total_net_profit:+,.0f} ({m.total_return:+.2%})  "
            f"SHARPE {m.sharpe_ratio:+.2f}  PF {m.profit_factor:.2f}  WIN {m.win_rate * 100:.1f}%  "
            f"MAX DD {m.equity_dd_max_pct * 100:.2f}%"
        )

        if mc_result is not None:
            fig = plt.figure(figsize=(10.0, 8.6), dpi=140, facecolor=_BG)
            axes = [
                fig.add_axes([0.07, 0.67, 0.79, 0.28], facecolor=_BG),
                fig.add_axes([0.07, 0.42, 0.79, 0.20], facecolor=_BG),
                fig.add_axes([0.07, 0.06, 0.79, 0.30], facecolor=_BG),
            ]
            plot_equity(result, ax=axes[0], title=header)
            plot_drawdown(result, ax=axes[1])
            plot_monte_carlo(mc_result, ax=axes[2], result=result)
        else:
            fig = plt.figure(figsize=(10.0, 5.8), dpi=140, facecolor=_BG)
            axes = [
                fig.add_axes([0.07, 0.46, 0.79, 0.47], facecolor=_BG),
                fig.add_axes([0.07, 0.08, 0.79, 0.31], facecolor=_BG),
            ]
            plot_equity(result, ax=axes[0], title=header)
            plot_drawdown(result, ax=axes[1])

        if save_path is not None:
            out = Path(save_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out, dpi=150, facecolor=_BG)
        return fig, axes
