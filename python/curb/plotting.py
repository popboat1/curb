from pathlib import Path
from typing import Optional, Union
import numpy as np


def plot_equity(result, ax=None, title: str = "Strategy Equity & Balance Curve"):
    import matplotlib.pyplot as plt

    created_fig = False
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 4))
        created_fig = True
    else:
        fig = ax.figure

    eq = np.asarray(result.equity_curve, dtype=np.float64)
    bal = np.asarray(result.balance_curve, dtype=np.float64)
    x = np.arange(len(eq))

    ax.plot(x, eq, label="Total Equity (Mark-to-Market)", color="#1f77b4", linewidth=1.4)
    if len(bal) == len(eq) and len(bal) > 0:
        ax.plot(x, bal, label="Realized Cash Balance", color="#2ca02c", linestyle="--", linewidth=1.0, alpha=0.8)

    ax.set_title(title)
    ax.set_xlabel("Event Step")
    ax.set_ylabel("Equity")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    if created_fig:
        fig.tight_layout()
    return fig, ax


def plot_drawdown(result, ax=None, title: str = "Underwater Drawdown (%)"):
    import matplotlib.pyplot as plt

    created_fig = False
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 3))
        created_fig = True
    else:
        fig = ax.figure

    eq = np.asarray(result.equity_curve, dtype=np.float64)
    if len(eq) > 0:
        peaks = np.maximum.accumulate(eq)
        dd_pct = np.where(peaks > 0.0, (eq - peaks) / peaks * 100.0, 0.0)
        x = np.arange(len(eq))
        ax.fill_between(x, dd_pct, 0.0, color="#d62728", alpha=0.35)
        ax.plot(x, dd_pct, color="#d62728", linewidth=1.0)

    ax.set_title(title)
    ax.set_xlabel("Event Step")
    ax.set_ylabel("Drawdown (%)")
    ax.grid(True, alpha=0.3)
    if created_fig:
        fig.tight_layout()
    return fig, ax


def plot_monte_carlo(mc_result, ax=None, max_sample_paths: int = 50, title: str = "Monte Carlo Equity Fan Chart"):
    import matplotlib.pyplot as plt

    created_fig = False
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 4.5))
        created_fig = True
    else:
        fig = ax.figure

    bands = mc_result.percentile_bands
    p05 = np.asarray(bands.p05, dtype=np.float64)
    p25 = np.asarray(bands.p25, dtype=np.float64)
    p50 = np.asarray(bands.p50, dtype=np.float64)
    p75 = np.asarray(bands.p75, dtype=np.float64)
    p95 = np.asarray(bands.p95, dtype=np.float64)
    x = np.arange(len(p50))

    # Plot a light subset of individual resampled paths
    n_paths = min(int(mc_result.num_paths), max_sample_paths)
    n_steps = int(mc_result.num_steps)
    if n_paths > 0 and n_steps == len(x):
        flat_paths = np.asarray(mc_result.paths, dtype=np.float64)
        paths_2d = flat_paths.reshape(int(mc_result.num_paths), n_steps)
        for i in range(n_paths):
            ax.plot(x, paths_2d[i], color="#7f7f7f", alpha=0.08, linewidth=0.6)

    ax.fill_between(x, p05, p95, color="#1f77b4", alpha=0.18, label="5th - 95th Percentile")
    ax.fill_between(x, p25, p75, color="#1f77b4", alpha=0.35, label="25th - 75th Percentile")
    ax.plot(x, p50, color="#0b3c5d", linewidth=1.8, label="Median Path (p50)")

    ax.set_title(
        f"{title} (Paths={mc_result.num_paths:,} | p95 DD={mc_result.drawdown_p95*100:.2f}% | "
        f"Ruin Prob={mc_result.ruin_probability*100:.2f}%)"
    )
    ax.set_xlabel("Trade #")
    ax.set_ylabel("Equity")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    if created_fig:
        fig.tight_layout()
    return fig, ax


def plot_tearsheet(
    result,
    mc_result=None,
    save_path: Optional[Union[str, Path]] = None,
    title: str = "CURB Backtest Tearsheet",
):
    import matplotlib.pyplot as plt

    rows = 3 if mc_result is not None else 2
    fig, axes = plt.subplots(rows, 1, figsize=(12, 4 * rows))

    m = result.metrics
    header = (
        f"{title} | Net Profit: {m.total_net_profit:,.2f} | Sharpe: {m.sharpe_ratio:.2f} | "
        f"PF: {m.profit_factor:.2f} | Win Rate: {m.win_rate*100:.1f}% | Max DD: {m.equity_dd_max_pct*100:.2f}%"
    )
    plot_equity(result, ax=axes[0], title=header)
    plot_drawdown(result, ax=axes[1])
    if mc_result is not None:
        plot_monte_carlo(mc_result, ax=axes[2])

    fig.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150)
    return fig, axes