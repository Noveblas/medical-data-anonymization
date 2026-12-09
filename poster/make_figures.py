"""Build the poster figures from results/experiments.csv.

Run from the repository root:
    python poster/make_figures.py
Outputs PNG (300 dpi) and SVG files in poster/figures/.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "poster" / "figures"
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#666666"
INK = "#191919"
TRAIN_DCR = 2.208  # train-train reference DCR (see notes column)

plt.rcParams.update({
    "font.size": 13, "axes.edgecolor": GREY, "axes.labelcolor": INK,
    "xtick.color": GREY, "ytick.color": GREY, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.8,
})


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def info_loss(df: pd.DataFrame) -> None:
    """Information loss vs k: own K-means microaggregation vs MDAV baseline."""
    basic = df[df["level"] == "basic"].copy()
    ks = sorted(basic["min_group_size"].astype(int).unique())
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    width = 0.36
    for i, (method, label, color) in enumerate(
        [("kmeans", "K-means (ours)", BLUE), ("mdav", "MDAV (baseline)", ORANGE)]
    ):
        rows = basic[basic["method"] == method].set_index("min_group_size")
        vals = [rows.loc[k, "info_loss"] for k in ks]
        xs = [j + (i - 0.5) * (width + 0.02) for j in range(len(ks))]
        bars = ax.bar(xs, vals, width, color=color, label=label)
        ax.bar_label(bars, fmt="%.1f", padding=3, color=INK, fontsize=11)
    ax.set_xticks(range(len(ks)), [f"k = {k}" for k in ks])
    ax.set_ylabel("Information loss (% SSE/SST)")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="x", visible=False)
    save(fig, "info_loss_vs_k")


def dcr(df: pd.DataFrame) -> None:
    """Distance to closest record of each synthetic generator."""
    synth = df[df["level"].isin(["medium", "high"])].copy()
    names = {"tabpfn": "TabPFN", "qwen_c": "Qwen (c) descriptions",
             "qwen_a": "Qwen (a) + 10 real rows", "qwen_b": "Qwen (b) LoRA"}
    synth["name"] = synth["method"].map(names)
    synth = synth.iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    colors = [ORANGE if c > 0 else BLUE for c in synth["exact_copies"]]
    bars = ax.barh(synth["name"], synth["dcr"], color=colors, height=0.55, zorder=2)
    for bar, d, c in zip(bars, synth["dcr"], synth["exact_copies"]):
        y = bar.get_y() + bar.get_height() / 2
        ax.text(bar.get_width() - 0.06, y, f"{d:.2f}", va="center", ha="right",
                color="white", fontsize=11, fontweight="bold")
        if c > 0:
            ax.text(bar.get_width() + 0.06, y, f"{int(c)} exact copies of real rows",
                    va="center", color=INK, fontsize=11)
    ax.axvline(TRAIN_DCR, color=GREY, ls="--", lw=1.5, zorder=1)
    ax.text(TRAIN_DCR, len(synth) - 0.45, " train-train", color=GREY, fontsize=10)
    ax.set_xlabel("Mean distance to closest real record (DCR)")
    ax.set_xlim(0, max(synth["dcr"]) * 1.15)
    ax.grid(axis="y", visible=False)
    save(fig, "synthetic_dcr")


if __name__ == "__main__":
    data = pd.read_csv(ROOT / "results" / "experiments.csv")
    info_loss(data)
    dcr(data)
    print(f"Figures written to {OUT}")
