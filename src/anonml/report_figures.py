"""Figures and LaTeX tables of the written report (report/main.tex).

Everything is read from the result tables that the pipeline already wrote
(results/tables/<dataset>/...): nothing is trained, anonymized or attacked again.
Run, from the repository root, after anonml-all has been run for both datasets:

    python -m anonml.report_figures

Outputs (overwritten on every run):
    report/figures/*.pdf   vector figures, sized for one column (3.3 in) or the full
                           page width (7 in) of the two-column template
    report/tables/*.tex    table bodies (\\input in main.tex)

Figure text is in Spanish because the report is in Spanish.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # files only, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from anonml.config import load_config, output_dirs
from anonml.utility.downstream import (
    TRADEOFF_STYLE,
    load_attack_summary,
    privacy_utility_table,
)

# Dataset name shown in the report -> data config.
DATASETS = {
    "Cleveland": "configs/data.yaml",
    "Ulianova": "configs/ulianova/data.yaml",
}
FAMILY_LABEL = {"kmeans": "K-means", "mdav": "MDAV"}
SYNTHETIC = ["tabpfn", "qwen_b", "qwen_a", "qwen_c"]  # from least to most "invented"
SYNTHETIC_LABEL = {"tabpfn": "TabPFN", "qwen_b": "Qwen (b) LoRA",
                   "qwen_a": "Qwen (a) ejemplos", "qwen_c": "Qwen (c) descripción"}
MODEL_LABEL = {"logistic": "Regresión logística", "forest": "Random forest"}
# Synthetic figure: the two classifiers in neutral inks (blue/orange already mean
# K-means/MDAV in the other figures), plus a second encoding (marker shape).
MODEL_STYLE = {"logistic": ("#191919", "o"), "forest": ("#8c8c8c", "s")}
GRID = "#e6e6e6"
COLUMN_WIDTH = 3.3   # inches, one column of the template
PAGE_WIDTH = 7.0     # inches, both columns

OUT = Path("report")


def style():
    """Small serif text that matches the Times body of the template."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666",
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "lines.linewidth": 2, "lines.markersize": 5,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })


def load_all():
    """Every table the report needs, one dict per dataset."""
    data = {}
    for name, path in DATASETS.items():
        cfg = load_config(path)
        tables = output_dirs(cfg)["tables"]
        test = pd.read_csv(tables / "utility" / "test_comparison.csv")
        attacks = load_attack_summary(cfg)
        data[name] = {
            "privacy_by_qi": pd.read_csv(tables / "privacy_by_qi.csv"),
            "anonymization": pd.read_csv(tables / "anonymization_summary.csv"),
            "attacks": attacks,
            "test": test,
            "tradeoff": privacy_utility_table(test, attacks),
            "n_test": int(test.n_test.iloc[0]),
            "n_train": int(attacks.set_index("released").loc["original", "n_targets"]),
        }
    return data


def save(fig, name):
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    path = OUT / "figures" / f"{name}.pdf"
    fig.savefig(path)
    plt.close(fig)
    print("written", path)


# --- Figure 1: uniqueness of the records as quasi-identifiers are added -----------

def fig_uniqueness(data):
    fig, axes = plt.subplots(1, 2, figsize=(COLUMN_WIDTH, 1.9), sharey=True)
    for ax, (name, d) in zip(axes, data.items()):
        t = d["privacy_by_qi"]
        # x labels: the first QI, then "+ next QI"
        labels = [t.quasi_identifiers.iloc[0]] + [
            "+" + q.split("+")[-1] for q in t.quasi_identifiers.iloc[1:]]
        x = np.arange(len(t))
        ax.bar(x, t.pct_unique, width=0.6, color="#257de0")
        for xi, v in zip(x, t.pct_unique):
            ax.text(xi, v + 2, f"{v:.0f}" if v >= 1 else "<0.1",
                    ha="center", va="bottom", fontsize=6.5, color="#191919")
        ax.set_xticks(x, labels, rotation=35, ha="right")
        ax.set_title(f"{name} (n = {int(t.n_records.iloc[0]):,})".replace(",", "."))
        ax.set_ylim(0, 112)
        ax.grid(axis="x", visible=False)
        ax.yaxis.set_major_formatter(PercentFormatter(100))
    axes[0].set_ylabel("Registros únicos")
    save(fig, "fig1_unicidad_qi")


# --- Figure 2: information loss and re-identification against k ------------------

def fig_loss_and_risk(data):
    """Rows: information loss, re-identification. Columns: datasets."""
    fig, axes = plt.subplots(2, 2, figsize=(COLUMN_WIDTH, 3.4), sharex=True)
    for col, (name, d) in enumerate(data.items()):
        anon = d["anonymization"]
        attacks = d["attacks"].set_index("released")
        ax_il, ax_re = axes[0, col], axes[1, col]
        for family, (color, marker) in TRADEOFF_STYLE.items():
            rows = anon[anon.method.eq(family)].sort_values("min_group_size")
            ks = rows.min_group_size.to_numpy()
            ax_il.plot(ks, rows.il_ratio, color=color, marker=marker,
                       label=FAMILY_LABEL[family])
            reid = [attacks.loc[f"{family}_k{k}", "reid_rate"] * 100 for k in ks]
            ax_re.plot(ks, reid, color=color, marker=marker, label=FAMILY_LABEL[family])
        k_line = np.array([3, 5, 10])
        ax_re.plot(k_line, 100 / k_line, color="#666666", linestyle="--", linewidth=1,
                   label="Cota $1/k$")
        original = attacks.loc["original", "reid_rate"] * 100
        ax_re.text(0.97, 0.95, f"original: {original:.1f}%", transform=ax_re.transAxes,
                   ha="right", va="top", fontsize=6.5, color="#191919")
        ax_il.set_title(name)
        ax_il.set_ylim(bottom=0)
        ax_re.set_ylim(0, 36)
        ax_re.set_xticks([3, 5, 10])
        ax_re.set_xlabel("$k$")
        for ax in (ax_il, ax_re):
            ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    axes[0, 0].set_ylabel("Pérdida de información\nSSE/SST")
    axes[1, 0].set_ylabel("Tasa de re-identificación")
    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "fig2_perdida_y_reid")


# --- Figure 3: homogeneity of the diagnosis inside the groups ---------------------

def fig_homogeneity(data):
    fig, axes = plt.subplots(1, 2, figsize=(COLUMN_WIDTH, 1.8), sharey=True)
    for ax, (name, d) in zip(axes, data.items()):
        attacks = d["attacks"].set_index("released")
        for family, (color, marker) in TRADEOFF_STYLE.items():
            ks = [3, 5, 10]
            share = [attacks.loc[f"{family}_k{k}", "pct_people_homogeneous"] for k in ks]
            ax.plot(ks, share, color=color, marker=marker, label=FAMILY_LABEL[family])
        ax.set_title(name)
        ax.set_xticks([3, 5, 10])
        ax.set_xlabel("$k$")
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    axes[0].set_ylabel("Personas en grupos\ncon diagnóstico único")
    axes[1].legend(frameon=False, loc="upper right")
    fig.tight_layout()
    save(fig, "fig3_homogeneidad")


# --- Figure 4: privacy-utility frontier of microaggregation -----------------------

def fig_frontier(data):
    """Columns: (dataset, classifier). X: re-identification (log), Y: AUC loss with CI."""
    fig, axes = plt.subplots(1, 4, figsize=(PAGE_WIDTH, 2.1))
    panels = [(n, m) for n in data for m in ("logistic", "forest")]
    for ax, (name, model) in zip(axes, panels):
        t = data[name]["tradeoff"]
        rows = t[t.model.eq(model) & t.comparable]
        ax.axhline(0, color="#666666", linewidth=0.8)
        for family, (color, marker) in TRADEOFF_STYLE.items():
            fam = rows[rows.family.eq(family)].sort_values("k")
            err = np.vstack([fam.auc_loss - fam.loss_ci_low, fam.loss_ci_high - fam.auc_loss])
            # Thin line joining k = 3 -> 5 -> 10 of one family (risk always falls with k,
            # so the rightmost point is k = 3 and the leftmost k = 10; said in the caption).
            # No k labels: the points of the two families are too close to label cleanly.
            ax.plot(fam.reid_rate, fam.auc_loss, color=color, linewidth=0.8, alpha=0.6)
            ax.errorbar(fam.reid_rate, fam.auc_loss, yerr=err, fmt=marker, color=color,
                        markersize=4.5, elinewidth=1, capsize=2,
                        markeredgecolor="white", markeredgewidth=0.6,
                        label=FAMILY_LABEL[family])
        orig = rows[rows.scenario.eq("original")]
        ax.plot(orig.reid_rate, orig.auc_loss, marker="*", color="#191919", markersize=8,
                linestyle="none", label="Original")
        ax.set_xscale("log")
        ax.set_xlim(0.04, 1.3)
        ax.set_xticks([0.05, 0.1, 0.2, 0.5, 1.0], ["5%", "10%", "20%", "50%", "100%"])
        ax.minorticks_off()
        ax.set_title(f"{name} · {MODEL_LABEL[model]}")
        ax.set_xlabel("Tasa de re-identificación")
        # Same y-range for the two classifiers of one dataset.
        both = data[name]["tradeoff"]
        both = both[both.comparable]
        span = max(both.loss_ci_high.abs().max(), both.loss_ci_low.abs().max()) * 1.35
        ax.set_ylim(-span, span)
    axes[0].set_ylabel("Pérdida de AUC\n(original − anonimizado)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "fig4_frontera_privacidad_utilidad")


# --- Figure 5: utility loss of the synthetic generators ---------------------------

def fig_synthetic(data):
    fig, axes = plt.subplots(1, 2, figsize=(COLUMN_WIDTH, 2.3), sharey=True)
    x = np.arange(len(SYNTHETIC))
    for ax, (name, d) in zip(axes, data.items()):
        t = d["tradeoff"].set_index(["scenario", "model"])
        for offset, (model, (color, marker)) in zip((-0.13, 0.13), MODEL_STYLE.items()):
            loss = np.array([t.loc[(s, model), "auc_loss"] for s in SYNTHETIC])
            low = np.array([t.loc[(s, model), "loss_ci_low"] for s in SYNTHETIC])
            high = np.array([t.loc[(s, model), "loss_ci_high"] for s in SYNTHETIC])
            ax.errorbar(x + offset, loss, yerr=[loss - low, high - loss], fmt=marker,
                        color=color, markersize=4, elinewidth=1, capsize=2,
                        label=MODEL_LABEL[model])
        ax.axhline(0, color="#666666", linewidth=0.8)
        ax.set_xticks(x, [SYNTHETIC_LABEL[s] for s in SYNTHETIC], rotation=35, ha="right")
        ax.grid(axis="x", visible=False)
        ax.set_title(f"{name} (test: {d['n_test']:,})".replace(",", "."))
    axes[0].set_ylabel("Pérdida de AUC\n(original − sintético)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "fig5_sinteticos_utilidad")


# --- LaTeX tables -------------------------------------------------------------

def pct(v, d=1):
    return f"{v * 100:.{d}f}"


def signed(v, d=4):
    """Number with its sign; a value that rounds to zero is written without sign."""
    if round(v, d) == 0:
        return f"{0:.{d}f}"
    return f"{v:+.{d}f}"


def table_microaggregation(data):
    """One row per dataset, method and k: IL, risk, homogeneity, inference gap, AUC loss."""
    lines = []
    for name, d in data.items():
        anon = d["anonymization"].set_index(["method", "min_group_size"])
        attacks = d["attacks"].set_index("released")
        t = d["tradeoff"].set_index(["scenario", "model"])
        o = attacks.loc["original"]
        lines.append(
            f"{name} & Original & -- & 0.0 & {pct(o.reid_rate)} & -- & "
            f"{o.gap * 100:+.1f} & {t.loc[('original', 'logistic'), 'roc_auc']:.3f} & "
            f"{t.loc[('original', 'forest'), 'roc_auc']:.3f} \\\\")
        for family in ("kmeans", "mdav"):
            for k in (3, 5, 10):
                rel = f"{family}_k{k}"
                a = attacks.loc[rel]
                cells = []
                for model in ("logistic", "forest"):
                    r = t.loc[(rel, model)]
                    cells.append(f"{signed(r.auc_loss)} [{signed(r.loss_ci_low)}, "
                                 f"{signed(r.loss_ci_high)}]")
                lines.append(
                    f" & {FAMILY_LABEL[family]} & {k} & "
                    f"{anon.loc[(family, k), 'il_ratio']:.1f} & {pct(a.reid_rate)} & "
                    f"{a.pct_people_homogeneous:.1f} & {a.gap * 100:+.1f} & "
                    f"{cells[0]} & {cells[1]} \\\\")
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    return lines


def table_synthetic(data):
    lines = []
    for name, d in data.items():
        attacks = d["attacks"].set_index("released")
        t = d["tradeoff"].set_index(["scenario", "model"])
        test = d["test"].set_index(["scenario", "model"])
        for i, s in enumerate(SYNTHETIC):
            a = attacks.loc[s]
            cells = []
            for model in ("logistic", "forest"):
                r = t.loc[(s, model)]
                cells.append(f"{r.auc_loss:.3f} [{signed(r.loss_ci_low, 3)}, "
                             f"{signed(r.loss_ci_high, 3)}]")
            pos_rate = test.loc[(s, "logistic"), "positive_rate"]
            lines.append(
                f"{name if i == 0 else ''} & {SYNTHETIC_LABEL[s]} & "
                f"{int(a.exact_copies_train)} & {pct(a.closer_to_train, 0)} & "
                f"{a.mia_auc:.2f} & {pct(pos_rate, 0)} & {cells[0]} & {cells[1]} \\\\")
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    return lines


def write_table(name, lines):
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    path = OUT / "tables" / f"{name}.tex"
    path.write_text("% Generated by python -m anonml.report_figures. Do not edit by hand.\n"
                    + "\n".join(lines) + "\n", encoding="utf-8")
    print("written", path)


def main():
    style()
    data = load_all()
    fig_uniqueness(data)
    fig_loss_and_risk(data)
    fig_homogeneity(data)
    fig_frontier(data)
    fig_synthetic(data)
    write_table("tabla_microagregacion", table_microaggregation(data))
    write_table("tabla_sinteticos", table_synthetic(data))


if __name__ == "__main__":
    main()
