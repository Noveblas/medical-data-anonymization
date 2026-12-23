"""Figures of the anonymization notebook. Each function builds one figure and returns it.

Microaggregation runs (groups, IL) and synthetic data (distributions, DCR).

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


# --- Synthetic data (TabPFN, later Qwen) ---------------------------------------------

def _grid(n_panels: int, n_cols: int, panel_size: tuple[float, float]):
    """Figure with n_panels axes in rows of n_cols; the unused axes are hidden."""
    n_rows = int(np.ceil(n_panels / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, squeeze=False,
                             figsize=(panel_size[0] * n_cols, panel_size[1] * n_rows))
    axes = axes.ravel()
    for ax in axes[n_panels:]:
        ax.set_visible(False)
    return fig, axes[:n_panels]


def plot_numeric_distributions(train: pd.DataFrame, synthetic: pd.DataFrame,
                               columns: list[str], label: str = "synthetic", n_cols: int = 3):
    """Histogram of every numeric column: train against synthetic, on the same bins.

    Bars show the share of records (density), so tables of different sizes compare.
    The bins cover both tables, so values outside the train range are visible.
    """
    with plt.rc_context(STYLE):
        fig, axes = _grid(len(columns), n_cols, (4, 2.8))
        for ax, col in zip(axes, columns):
            values = pd.concat([train[col], synthetic[col]])
            bins = np.histogram_bin_edges(values, bins=20)
            ax.hist(train[col], bins=bins, density=True, color=SERIES_COLORS[0],
                    alpha=0.55, label="train")
            ax.hist(synthetic[col], bins=bins, density=True, histtype="step",
                    color=SERIES_COLORS[1], linewidth=2, label=label)
            ax.set(title=col, ylabel="density")
            ax.grid(axis="x", visible=False)
        axes[0].legend()
        fig.tight_layout()
    return fig


def plot_categorical_distributions(train: pd.DataFrame, synthetic: pd.DataFrame,
                                   columns: list[str], label: str = "synthetic",
                                   n_cols: int = 4):
    """% of records with each code, train and synthetic side by side, one panel per column."""
    with plt.rc_context(STYLE):
        fig, axes = _grid(len(columns), n_cols, (3.2, 2.6))
        for ax, col in zip(axes, columns):
            train_pct = 100 * train[col].value_counts(normalize=True)
            synth_pct = 100 * synthetic[col].value_counts(normalize=True)
            codes = sorted(set(train_pct.index) | set(synth_pct.index))
            x = np.arange(len(codes))
            ax.bar(x - 0.2, [train_pct.get(c, 0) for c in codes], width=0.38,
                   color=SERIES_COLORS[0], label="train")
            ax.bar(x + 0.2, [synth_pct.get(c, 0) for c in codes], width=0.38,
                   color=SERIES_COLORS[1], label=label)
            ax.set_xticks(x, [f"{c:g}" for c in codes])
            ax.set(title=col, ylabel="% of records")
            ax.grid(axis="x", visible=False)
        axes[0].legend()
        fig.tight_layout()
    return fig


def plot_dcr(synthetic_dcr: np.ndarray, reference_dcr: np.ndarray, label: str = "synthetic",
             n_columns: int = 14):
    """Distance to the closest train record: synthetic rows against the train-train reference.

    Same bins for both; dashed lines mark the medians. DCR = 0 is an exact copy.
    n_columns: number of generated columns used in the distance, written in the title
    (default 14, Cleveland; Ulianova: len(synthetic.generated_columns(data_cfg)) = 12).
    """
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(7, 3.4))
        bins = np.histogram_bin_edges(np.concatenate([synthetic_dcr, reference_dcr]), bins=30)
        ax.hist(reference_dcr, bins=bins, density=True, color=SERIES_COLORS[0], alpha=0.55,
                label="train → closest other train record")
        ax.hist(synthetic_dcr, bins=bins, density=True, histtype="step",
                color=SERIES_COLORS[1], linewidth=2, label=f"{label} → closest train record")
        for d, color in ((reference_dcr, SERIES_COLORS[0]), (synthetic_dcr, SERIES_COLORS[1])):
            ax.axvline(np.median(d), color=color, linestyle="--", linewidth=1)
        ax.set(title=f"Distance to closest record ({n_columns} columns scaled with train)",
               xlabel="Euclidean distance (scaled units)", ylabel="density")
        ax.grid(axis="x", visible=False)
        ax.legend()
        fig.tight_layout()
    return fig


def plot_lora_loss(loss: pd.DataFrame):
    """LoRA loss per epoch: train (mean of the steps and evaluated in fixed column order) and val.

    loss is results/tables/<name>/qwen_lora_loss.csv. train in fixed order and val use the
    same text format, so the gap between them is the one to compare.
    """
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(6, 3.4))
        ax.plot(loss["epoch"], loss["train_loss"], marker="o", color=SERIES_COLORS[0],
                linestyle="--", label="train (mean of steps, random column order)")
        ax.plot(loss["epoch"], loss["train_loss_fixed_order"], marker="o",
                color=SERIES_COLORS[0], label="train (fixed column order)")
        ax.plot(loss["epoch"], loss["val_loss"], marker="o", color=SERIES_COLORS[1],
                label="val (fixed column order)")
        ax.set(title="LoRA fine-tuning of Qwen3-1.7B", xlabel="epoch",
               ylabel="cross-entropy per token")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend()
        fig.tight_layout()
    return fig
