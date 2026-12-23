"""EDA figures. Each function builds one figure and returns it (it does not save it).

Colours: two fixed, colour-blind-safe hues for the binary target
(blue = 0 / no disease, orange = 1 / disease; e.g. Cleveland num_bin, Ulianova
cardio), and a blue-grey-red diverging
map for correlations (grey = no correlation).
"""
from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

# Fixed colours (always the same meaning in every figure).
CLASS_COLORS = {"0": "#257de0", "1": "#f47230"}            # target_bin = 0 / 1
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # fixed order, never cycled
SINGLE_COLOR = "#257de0"
INK, INK_SECONDARY, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
DIVERGING = LinearSegmentedColormap.from_list("blue_grey_red", ["#1757ac", "#efefef", "#c93a3b"])

STYLE = {
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK_SECONDARY,
    "axes.titlecolor": INK,
    "axes.titlesize": 11,
    "axes.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.color": INK_SECONDARY,
    "ytick.color": INK_SECONDARY,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.frameon": False,
    "legend.fontsize": 8,
}


def _grid(n_plots: int, n_cols: int = 3, size: tuple[float, float] = (4.0, 3.0)):
    """Figure with enough subplots for n_plots; unused axes are hidden."""
    n_rows = math.ceil(n_plots / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(size[0] * n_cols, size[1] * n_rows), squeeze=False)
    axes = axes.ravel()
    for ax in axes[n_plots:]:
        ax.set_visible(False)
    return fig, axes[:n_plots]


def _class_legend(fig, axes, target_bin: str) -> None:
    """Remove the per-subplot legends and add one legend at the top of the figure."""
    for ax in axes:
        if ax.get_legend() is not None:
            ax.get_legend().remove()
    handles = [Patch(color=CLASS_COLORS[c], label=f"{target_bin} = {c}") for c in ("0", "1")]
    fig.legend(handles=handles, loc="upper right", ncols=2, bbox_to_anchor=(1.0, 1.0))


def _with_class_label(df: pd.DataFrame, target_bin: str) -> pd.DataFrame:
    """Copy with the binary target as text ('0'/'1') so seaborn treats it as a category."""
    return df.assign(**{target_bin: df[target_bin].astype(str)})


def plot_target(df: pd.DataFrame, target: str, target_bin: str, threshold: float = 0):
    """Bar charts of the original target and of its binary version.

    If the target is already binary (target == target_bin, e.g. Ulianova
    'cardio'), only one chart is drawn. `threshold` is the binarization rule
    (target_bin = 1 if target > threshold), used in the title.
    """
    with plt.rc_context(STYLE):
        if target_bin == target:
            fig, ax2 = plt.subplots(figsize=(4, 3.2))
            panels = []
        else:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.2), gridspec_kw={"width_ratios": [5, 2]})
            counts = df[target].value_counts().sort_index()
            ax1.bar(counts.index.astype(str), counts.values, color=SINGLE_COLOR, width=0.7)
            # Range of the original codes, e.g. Cleveland num: "0-4".
            low, high = (_int_label(str(v)) for v in (df[target].min(), df[target].max()))
            ax1.set(title=f"{target} (original, {low}-{high})", xlabel=target, ylabel="records")
            panels = [(ax1, counts.values)]

        counts_bin = df[target_bin].value_counts().sort_index()
        labels = counts_bin.index.astype(str)
        ax2.bar(labels, counts_bin.values, color=[CLASS_COLORS[c] for c in labels], width=0.6)
        rule = "binary target" if target_bin == target else f"{target} > {threshold}"
        ax2.set(title=f"{target_bin} ({rule})", xlabel=target_bin, ylabel="records")
        panels.append((ax2, counts_bin.values))

        for ax, values in panels:
            ax.grid(axis="x", visible=False)
            for patch, value in zip(ax.patches, values):
                ax.annotate(f"{value}", (patch.get_x() + patch.get_width() / 2, patch.get_height()),
                            ha="center", va="bottom", fontsize=8, color=INK, xytext=(0, 2),
                            textcoords="offset points")
        fig.tight_layout()
    return fig


def plot_numeric_distributions(df: pd.DataFrame, numeric: list[str], target_bin: str):
    """Histogram of every numeric column, one curve per class of the binary target.

    Densities (not counts) so both classes are comparable despite different sizes.
    """
    data = _with_class_label(df, target_bin)
    with plt.rc_context(STYLE):
        fig, axes = _grid(len(numeric))
        for ax, col in zip(axes, numeric):
            # Few distinct values (e.g. ca = 0-3): one bar per value instead of bins.
            discrete = data[col].nunique() <= 10
            sns.histplot(data=data, x=col, hue=target_bin, palette=CLASS_COLORS,
                         hue_order=["0", "1"], stat="density", common_norm=False,
                         discrete=discrete, shrink=0.8 if discrete else 1,
                         multiple="dodge" if discrete else "layer",
                         element="bars" if discrete else "step",
                         fill=True, alpha=0.6 if discrete else 0.25, ax=ax,
                         **({"edgecolor": "white", "linewidth": 1} if discrete else {"linewidth": 1.5}))
            ax.set(title=col, xlabel="", ylabel="density")
        _class_legend(fig, axes, target_bin)
        fig.suptitle(f"Numeric variables by {target_bin}", color=INK, x=0.02, ha="left")
        fig.tight_layout()
    return fig


def plot_numeric_boxplots(df: pd.DataFrame, numeric: list[str], target_bin: str):
    """Box plots per class: median, quartiles and IQR outliers (the dots)."""
    data = _with_class_label(df, target_bin)
    with plt.rc_context(STYLE):
        fig, axes = _grid(len(numeric))
        for ax, col in zip(axes, numeric):
            sns.boxplot(data=data, x=target_bin, y=col, hue=target_bin,
                        palette=CLASS_COLORS, order=["0", "1"], legend=False, width=0.5,
                        saturation=1, linewidth=1, fliersize=3, ax=ax)
            ax.set(title=col, xlabel=target_bin, ylabel="")
            ax.grid(axis="x", visible=False)
        fig.suptitle(f"Outliers (IQR rule) by {target_bin}", color=INK)
        fig.tight_layout()
    return fig


def plot_categorical_counts(df: pd.DataFrame, categorical: list[str], target_bin: str):
    """Count of every code of each categorical column, split by the binary target."""
    data = _with_class_label(df, target_bin)
    with plt.rc_context(STYLE):
        fig, axes = _grid(len(categorical))
        for ax, col in zip(axes, categorical):
            sns.countplot(data=data, x=col, hue=target_bin, palette=CLASS_COLORS,
                          hue_order=["0", "1"], saturation=1, edgecolor="white", linewidth=1,
                          ax=ax)
            ax.set(title=col, xlabel="code", ylabel="records")
            ax.grid(axis="x", visible=False)
            # Codes are read as floats (1.0); show them as integers.
            ax.set_xticks(ax.get_xticks(), [_int_label(t.get_text()) for t in ax.get_xticklabels()])
        _class_legend(fig, axes, target_bin)
        fig.suptitle(f"Categorical variables by {target_bin}", color=INK, x=0.02, ha="left")
        fig.tight_layout()
    return fig


def plot_correlations(corr: pd.DataFrame):
    """Heat map of a correlation matrix, from -1 (blue) through 0 (grey) to +1 (red).

    Only the lower triangle is drawn: the matrix is symmetric and the diagonal is always 1.
    """
    # Drop the first row and last column: below the diagonal they would be empty.
    corr = corr.iloc[1:, :-1]
    hide = np.triu(np.ones(corr.shape, dtype=bool), k=1)
    with plt.rc_context({**STYLE, "axes.grid": False}):
        size = 0.55 * len(corr) + 2
        fig, ax = plt.subplots(figsize=(size + 1, size))
        sns.heatmap(corr, mask=hide, cmap=DIVERGING, vmin=-1, vmax=1, center=0, annot=True, fmt=".2f",
                    annot_kws={"fontsize": 7}, square=True, linewidths=1, linecolor="white",
                    cbar_kws={"shrink": 0.7, "label": "Spearman correlation"}, ax=ax)
        ax.set_title("Spearman correlations (numeric, binary and target)")
        fig.tight_layout()
    return fig


def plot_privacy_by_qi(table: pd.DataFrame, k_values: list[int]):
    """Percentage of records in unique or small classes as QIs are added.

    `table` is the output of privacy.privacy_by_qi_prefix.
    """
    series = [("pct_unique", "unique (class size 1)")]
    series += [(f"pct_below_k{k}", f"class size < {k}") for k in k_values]
    series = series[: len(SERIES_COLORS)]
    labels = _qi_prefix_labels(table["quasi_identifiers"])
    width = 0.8 / len(series)
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(9, 3.8))
        for i, ((column, name), color) in enumerate(zip(series, SERIES_COLORS)):
            positions = [x + (i - (len(series) - 1) / 2) * width for x in range(len(labels))]
            ax.bar(positions, table[column], width=width * 0.92, color=color, label=name)
        ax.set_xticks(range(len(labels)), labels)
        ax.set(ylim=(0, 100), ylabel="Percentage of records", xlabel="Quasi-identifiers (added cumulatively)")
        ax.set_title("Unique and small classes before anonymization", pad=44)
        ax.grid(axis="x", visible=False)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=len(series),
                  title="Nested thresholds (percentages are not additive)")
        fig.tight_layout()
    return fig


def plot_class_sizes(distribution: pd.DataFrame, qi: list[str]):
    """Number of records per equivalence-class size (output of class_size_distribution)."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(6, 3.2))
        ax.bar(distribution["class_size"].astype(str), distribution["n_records"], color=SINGLE_COLOR, width=0.6)
        ax.set(xlabel="Equivalence class size", ylabel="Number of records",
               title=f"Class sizes before anonymization\nQI = {', '.join(qi)}")
        ax.grid(axis="x", visible=False)
        fig.tight_layout()
    return fig


def _int_label(text: str) -> str:
    try:
        value = float(text)
    except ValueError:
        return text
    return str(int(value)) if value.is_integer() else text


def _qi_prefix_labels(names: pd.Series) -> list[str]:
    """'age', 'age+sex', ... -> 'age', '+ sex', ... (shorter axis labels)."""
    labels = []
    for name in names:
        parts = name.split("+")
        labels.append(parts[0] if len(parts) == 1 else f"+ {parts[-1]}")
    return labels
