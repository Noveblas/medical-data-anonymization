"""Figures of the anonymization notebook. Each function builds one figure and returns it.

Same style and fixed colours as the EDA figures (anonml.eda.plots): one colour per
method, always in the same order.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

from anonml.eda.plots import INK, INK_SECONDARY, SERIES_COLORS, STYLE


def show(fig) -> None:
    """Display a figure once in a notebook, then close it.

    The inline backend does not always display figures by itself (in our
    environment only the first figure of the kernel appeared). Displaying it
    explicitly and closing it shows every figure exactly once in any setup.
    """
    from IPython.display import display  # only needed inside notebooks

    display(fig)
    plt.close(fig)


def plot_groups_pca(panels: list[dict]):
    """One scatter per panel: original records coloured by group, joined to their anonymized point.

    Each panel is a dict with: title, coords (original, n x 2), coords_anon (n x 2),
    labels, explained (variance ratio of the 2 components).
    With tens of groups the colours repeat; the grey lines (record -> released point)
    show which records share a group.
    """
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(panels), figsize=(5.5 * len(panels), 4.6), squeeze=False)
        for ax, p in zip(axes[0], panels):
            coords, anon = p["coords"], p["coords_anon"]
            ax.plot(np.vstack([coords[:, 0], anon[:, 0]]), np.vstack([coords[:, 1], anon[:, 1]]),
                    color="#bbbbbb", linewidth=0.6, zorder=1)
            ax.scatter(coords[:, 0], coords[:, 1], c=p["labels"] % 20, cmap="tab20",
                       vmin=0, vmax=19, s=18, edgecolor="white", linewidth=0.4, zorder=2)
            ax.scatter(anon[:, 0], anon[:, 1], marker="x", color=INK, s=22, linewidth=1, zorder=3)
            ev = p["explained"]
            ax.set(title=p["title"], xlabel=f"PC1 ({100 * ev[0]:.0f} % of variance)",
                   ylabel=f"PC2 ({100 * ev[1]:.0f} % of variance)")
        fig.suptitle("Dots: original records (colour = group). Crosses: released (anonymized) values",
                     color=INK_SECONDARY, fontsize=9)
        fig.tight_layout()
    return fig


def plot_il_and_sizes(summary: pd.DataFrame):
    """Information loss and group sizes (mean, with min-max range) against k, per method."""
    with plt.rc_context(STYLE):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6))
        for color, (method, runs) in zip(SERIES_COLORS, summary.groupby("method", sort=False)):
            runs = runs.sort_values("min_group_size")
            k = runs["min_group_size"]
            ax1.plot(k, runs["il_ratio"], marker="o", color=color, label=method)
            ax2.plot(k, runs["mean_group_size"], marker="o", color=color, label=f"{method} mean")
            ax2.fill_between(k, runs["smallest_group"], runs["largest_group"], color=color,
                             alpha=0.15, label=f"{method} min-max")
        k_values = sorted(summary["min_group_size"].unique())
        ax2.plot(k_values, k_values, linestyle="--", color=INK_SECONDARY, linewidth=1,
                 label="size = k")
        ax1.set(title="Information loss", xlabel="k", ylabel="IL = 100·SSE/SST (%)")
        ax2.set(title="Group sizes", xlabel="k", ylabel="records per group")
        for ax in (ax1, ax2):
            ax.set_xticks(k_values)
            ax.legend()
        fig.tight_layout()
    return fig


def plot_group_size_distribution(panels: list[tuple[str, np.ndarray, int]], n_cols: int = 3):
    """Bar chart of how many groups have each size, one panel per (title, labels, k).

    The dashed line marks k: no bar may be on its left once the groups are final.
    """
    n_rows = int(np.ceil(len(panels) / n_cols))
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 2.8 * n_rows), squeeze=False)
        axes = axes.ravel()
        for ax in axes[len(panels):]:
            ax.set_visible(False)
        for ax, (title, labels, k) in zip(axes, panels):
            _, size_of_each_group = np.unique(labels, return_counts=True)
            sizes, n_groups = np.unique(size_of_each_group, return_counts=True)
            ax.bar(sizes, n_groups, color=SERIES_COLORS[0], width=0.7)
            ax.axvline(k - 0.5, color=INK_SECONDARY, linestyle="--", linewidth=1)
            ax.set(title=title, xlabel="group size (records)", ylabel="groups")
            ax.grid(axis="x", visible=False)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))     # sizes and counts are integers
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        fig.tight_layout()
    return fig
