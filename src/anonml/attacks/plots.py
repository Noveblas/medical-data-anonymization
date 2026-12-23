"""Figures of the attack notebook (notebooks/04_attacks.ipynb). Each function returns one figure.

Same style and fixed colours as the EDA and anonymization figures (anonml.eda.plots):
one colour per method or release, always in the same order. Dashed grey lines are
references (1/k, random guessing, majority class).
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from anonml.anonymization.plots import show  # noqa: F401  (used by the notebook as plots.show)
from anonml.config import binary_target
from anonml.eda.plots import INK_SECONDARY, SERIES_COLORS, STYLE

MICRO_METHODS = ["kmeans", "mdav"]                          # colours 1 and 2
SYNTHETIC = ["tabpfn", "qwen_c", "qwen_a", "qwen_b"]        # colours 1 to 4
SYNTHETIC_COLOR = {name: SERIES_COLORS[i] for i, name in enumerate(SYNTHETIC)}


def _split_micro(summary: pd.DataFrame) -> pd.DataFrame:
    """Rows of microaggregated releases, with method and k as columns."""
    micro = summary[summary["released"].str.contains("_k")].copy()
    micro[["method", "k"]] = micro["released"].str.rsplit("_k", n=1, expand=True)
    micro["k"] = micro["k"].astype(int)
    return micro.sort_values(["method", "k"])


def plot_linkage_vs_k(summary: pd.DataFrame):
    """Left: re-identification rate against k, with the 1/k bound. Right: own group found."""
    micro = _split_micro(summary)
    k_values = sorted(micro["k"].unique())
    with plt.rc_context(STYLE):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6))
        for color, method in zip(SERIES_COLORS, MICRO_METHODS):
            runs = micro[micro["method"] == method]
            ax1.plot(runs["k"], 100 * runs["reid_rate"], marker="o", color=color, label=method)
            ax2.plot(runs["k"], 100 * runs["group_found_rate"], marker="o", color=color,
                     label=method)
        ax1.plot(k_values, [100 / k for k in k_values], linestyle="--", color=INK_SECONDARY,
                 linewidth=1, label="1/k (upper bound)")
        ax1.set(title="Linkage attack: people re-identified", xlabel="k",
                ylabel="expected re-identification (%)", ylim=(0, None))
        ax2.set(title="Attacker lands on the person's own group", xlabel="k",
                ylabel="own group found (%)", ylim=(0, 105))
        for ax in (ax1, ax2):
            ax.set_xticks(k_values)
            ax.legend()
        # Reference: re-identification on the original data (row "original", if attacked).
        original = summary[summary["released"] == "original"]
        if len(original):
            fig.suptitle("Original data (no anonymization): "
                         f"{100 * original['reid_rate'].iloc[0]:.0f} % re-identified",
                         color=INK_SECONDARY, fontsize=9)
        fig.tight_layout()
    return fig


def plot_homogeneous_vs_k(summary: pd.DataFrame):
    """% of people whose group has a single diagnosis (attribute disclosed without linkage)."""
    micro = _split_micro(summary)
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(5, 3.6))
        for color, method in zip(SERIES_COLORS, MICRO_METHODS):
            runs = micro[micro["method"] == method]
            ax.plot(runs["k"], runs["pct_people_homogeneous"], marker="o", color=color,
                    label=method)
        ax.set(title="People in a group with one diagnosis only", xlabel="k",
               ylabel="people (%)", ylim=(0, None))
        ax.set_xticks(sorted(micro["k"].unique()))
        ax.legend()
        fig.tight_layout()
    return fig


def plot_membership(summary: pd.DataFrame):
    """Synthetic data. Left: membership-inference AUC (mean ± std). Right: closer to train."""
    synth = summary.set_index("released").reindex(SYNTHETIC).dropna(how="all")
    if synth.empty or "mia_auc" not in synth:
        # e.g. Ulianova: only microaggregated releases. The notebook checks this first.
        raise ValueError("No synthetic release in the summary: nothing to plot")
    x = np.arange(len(synth))
    colors = [SYNTHETIC_COLOR[name] for name in synth.index]
    with plt.rc_context(STYLE):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6))
        ax1.bar(x, synth["mia_auc"], yerr=synth["mia_auc_std"], color=colors, width=0.6,
                capsize=4, ecolor=INK_SECONDARY)
        ax2.bar(x, 100 * synth["closer_to_train"], yerr=100 * synth["closer_to_train_std"],
                color=colors, width=0.6, capsize=4, ecolor=INK_SECONDARY)
        ax1.axhline(0.5, linestyle="--", color=INK_SECONDARY, linewidth=1,
                    label="0.5 = random guessing")
        ax2.axhline(50, linestyle="--", color=INK_SECONDARY, linewidth=1,
                    label="50 % = no memorization")
        ax1.set(title="Membership inference", ylabel="ROC AUC", ylim=(0, 1))
        ax2.set(title="Synthetic rows closer to train than to test", ylabel="rows (%)",
                ylim=(0, 100))
        for ax in (ax1, ax2):
            ax.set_xticks(x, synth.index)
            ax.legend(loc="upper left")
        # Number of repetitions from the summary (attack config); 5 if it is not there.
        n_rep = int(synth["repetitions"].max()) if "repetitions" in synth else 5
        fig.suptitle(f"Bars: mean of {n_rep} repetitions; error bars: std over the train "
                     "subsamples", color=INK_SECONDARY, fontsize=9)
        fig.tight_layout()
    return fig


def plot_membership_distances(panels: list[tuple[str, pd.DataFrame]]):
    """One panel per synthetic release: distance to the closest synthetic row, members vs not.

    panels: (name, output of membership.membership_distances). If the two histograms
    overlap, the attacker cannot tell members from non-members.
    """
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.2),
                                 sharey=True, squeeze=False)
        for ax, (name, d) in zip(axes[0], panels):
            bins = np.histogram_bin_edges(d["distance"], bins=15)
            ax.hist(d.loc[d["member"], "distance"], bins=bins, color=SERIES_COLORS[0],
                    alpha=0.55, label="members (train)")
            ax.hist(d.loc[~d["member"], "distance"], bins=bins, histtype="step",
                    color=SERIES_COLORS[1], linewidth=2, label="non-members (test)")
            ax.set(title=name, xlabel="distance to closest synthetic row")
        axes[0][0].set_ylabel("people")
        axes[0][0].legend()
        fig.suptitle("Distance 0 = the person's record is published as is",
                     color=INK_SECONDARY, fontsize=9)
        fig.tight_layout()
    return fig


def plot_attribute_inference(summary: pd.DataFrame, data_cfg: dict | None = None,
                             n_test: int | None = None):
    """Accuracy of the k-NN attack on the binary target: members vs non-members, per release.

    data_cfg gives the target name (binary_target) and the number of QIs for the title;
    n_test is the number of test people (len(test)) for the note. Without them the
    Cleveland values are written (num_bin, 5 QIs, 46 test people).
    The standard error in the note is the median gap_se of the summary.
    """
    target = binary_target(data_cfg) if data_cfg is not None else "num_bin"
    n_qi = len(data_cfg["quasi_identifiers"]) if data_cfg is not None else 5
    n_test = n_test if n_test is not None else 46
    note = "Gap members - non-members = leak about the people in the release"
    if "gap_se" in summary:
        note += f"; std. error of the gap ≈ {100 * summary['gap_se'].median():.0f} points"
    note += f" (only {n_test} test people)"
    x = np.arange(len(summary))
    width = 0.38
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(11, 3.8))
        ax.bar(x - width / 2, 100 * summary["acc_members"], width, color=SERIES_COLORS[0],
               label="members (train people)")
        ax.bar(x + width / 2, 100 * summary["acc_non_members"], width, color=SERIES_COLORS[1],
               label="non-members (test people)")
        baseline = 100 * summary["baseline_non_members"].median()
        ax.axhline(baseline, linestyle="--", color=INK_SECONDARY, linewidth=1,
                   label=f"majority class ({baseline:.0f} %)")
        ax.set_xticks(x, summary["released"], rotation=30, ha="right")
        ax.set(title=f"Attribute inference of the diagnosis ({target}) from the {n_qi} QIs",
               ylabel="accuracy (%)", ylim=(0, 100))
        ax.legend(loc="upper right", ncols=3)
        fig.suptitle(note, color=INK_SECONDARY, fontsize=9)
        fig.tight_layout()
    return fig
