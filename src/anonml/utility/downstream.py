"""Compare fixed baseline pipelines on one delivered batch (processed splits + releases).

The dataset (columns, binary target) comes from the data config and the list of
released training sets from the prediction config, so the same code runs for
Cleveland and for Ulianova.
"""

import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from scipy.stats import spearmanr

from anonml.config import binary_target, output_dirs, processed_columns, resolve_path
from anonml.prediction.evaluate import evaluate_split
from anonml.prediction.models import features
from anonml.prediction.train import fit_models
from anonml.utility.bootstrap import add_test_intervals
from anonml.utils.io import save_figure, save_table

METRICS = ["roc_auc", "accuracy", "f1", "precision", "sensitivity", "specificity"]
SYNTHETIC = ("tabpfn", "qwen_a", "qwen_b", "qwen_c")
# Releases used when the prediction config has no `releases` key (today's Cleveland list).
# The order matters: it is the row order of the output tables.
DEFAULT_RELEASES = [f"{family}_k{k}" for family in ("kmeans", "mdav") for k in (3, 5, 10)]
DEFAULT_RELEASES += list(SYNTHETIC)
DEFAULT_RELEASED_DIR = "data/anonymized"
MARKERS = ("o", "s", "^", "D", "v")  # one marker per microaggregation family in the plots
FAMILY_LABELS = {"kmeans": "K-means", "mdav": "MDAV"}  # nicer names in the bar figure


def parse_release(name):
    """Split a release name: 'kmeans_k3' -> ('kmeans', 3); any other name -> ('synthetic', None)."""
    match = re.fullmatch(r"(.+)_k(\d+)", name)
    if match:
        return match.group(1), int(match.group(2))
    return "synthetic", None


def read_frame(path, cfg, *, require_id):
    """Read by column name, separating traceability from clinical content."""
    frame = pd.read_csv(path)
    if require_id and "row_id" not in frame:
        raise ValueError(f"{path.name}: missing row_id")
    if "row_id" in frame:
        frame = frame.set_index("row_id")
        if require_id and (frame.index.hasnans or not frame.index.is_unique):
            raise ValueError(f"{path.name}: missing or duplicate row_id")
    columns = processed_columns(cfg)  # Cleveland: 14 raw columns + num_bin
    if set(frame.columns) != set(columns):
        raise ValueError(f"{path.name}: unexpected schema: {set(columns) ^ set(frame.columns)}")
    frame = frame[columns].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError(f"{path.name}: missing or infinite value")
    for col, allowed in (cfg.get("allowed_values") or {}).items():
        # allowed_values may name a raw column that is not exported (e.g. a dropped id).
        if col in frame and not frame[col].isin(allowed).all():
            raise ValueError(f"{path.name}: invalid codes in {col}")
    labels = frame[binary_target(cfg)]
    problem = set(labels) != {0, 1}  # the binary target must have both classes, nothing else
    opts = cfg.get("binarize_target") or {}
    if opts.get("enabled", False):
        # Derived label (Cleveland: num_bin == num > 0) must agree with the raw target.
        problem = problem or not labels.eq(frame[cfg["target"]].gt(opts["threshold"])).all()
    if problem:
        raise ValueError(f"{path.name}: invalid or inconsistent labels or missing class")
    return frame


def load_batch(cfg, releases=None, released_dir=DEFAULT_RELEASED_DIR):
    """Validate the delivered splits and the listed releases without regenerating data.

    `releases` is a list of release names (default: DEFAULT_RELEASES). A name like
    '<family>_k<int>' is a microaggregated copy of train; any other name is synthetic.
    """
    directory = output_dirs(cfg)["processed"]
    splits = {}
    seen = set()
    for name in ("train", "val", "test"):
        frame = read_frame(directory / f"{name}.csv", cfg, require_id=True)
        if frame.empty or seen.intersection(frame.index):
            raise ValueError(f"{name}: empty split or overlapping row_id")
        seen.update(frame.index)
        splits[name] = frame
    train = splits["train"]
    batch = {"original": ("original", None, train)}
    directory = resolve_path(released_dir) / cfg["name"]
    unchanged = train.columns.difference(cfg["quasi_identifiers"])
    for name in DEFAULT_RELEASES if releases is None else releases:
        family, k = parse_release(name)
        if family == "synthetic":
            # Synthetic rows are new records: no row_id and nothing to compare with train.
            frame = read_frame(directory / f"{name}.csv", cfg, require_id=False)
        else:
            frame = read_frame(directory / f"{name}.csv", cfg, require_id=True)
            a, b = frame[unchanged].sort_index(), train[unchanged].sort_index()
            if not a.index.equals(b.index) or not np.array_equal(a.to_numpy(), b.to_numpy()):
                raise ValueError(f"{name}: row_id, labels or non-anonymized values differ")
        batch[name] = (family, k, frame)
    return splits, batch


def training_audit(releases, label="num_bin"):
    """Count complete clinical rows, including labels, ignoring index and column order.

    `label` is the binary target column (binary_target(cfg)).
    """
    train = releases["original"][2]
    reference = pd.MultiIndex.from_frame(train)
    rows = []
    for name, (family, k, frame) in releases.items():
        keys = pd.MultiIndex.from_frame(frame[train.columns])
        matches = keys.isin(reference)
        positives = int(frame[label].sum())
        rows.append(
            {
                "scenario": name,
                "family": family,
                "k": k,
                "n_train": len(frame),
                "positive": positives,
                "negative": len(frame) - positives,
                "positive_rate": positives / len(frame),
                "duplicate_excess": keys.duplicated().sum(),
                "exact_train_matches": matches.sum(),
                "distinct_matches": keys[matches].nunique(),
            }
        )
    return pd.DataFrame(rows)


def microaggregation_layout(test):
    """Families (in table order) and sorted k values of the microaggregated releases."""
    families = [f for f in test.family.unique() if f not in ("original", "synthetic")]
    k_values = sorted(int(k) for k in test.k.dropna().unique())
    return families, k_values


def plot_utility(test, name="cleveland"):
    """Show test ROC-AUC against each model's freshly computed original reference.

    `name` is the dataset name (cfg["name"]). The right column (synthetic releases)
    is only drawn when the table has synthetic releases.
    """
    families, k_values = microaggregation_layout(test)
    has_synthetic = test.family.eq("synthetic").any()
    ncols = 2 if has_synthetic else 1
    fig, axes = plt.subplots(
        3, ncols, figsize=(5 * ncols, 8), sharey=True, layout="constrained", squeeze=False
    )
    for (model, rows), row in zip(test.groupby("model", sort=False), axes, strict=True):
        original = rows.loc[rows.scenario == "original", "roc_auc"].item()
        for ax in row:
            ax.axhline(original, color="0.35", linestyle="--", label="Original")
        for i, family in enumerate(families):
            group = rows[rows.family == family].sort_values("k")
            row[0].plot(group.k, group.roc_auc, marker=MARKERS[i % len(MARKERS)], label=family)
        if has_synthetic:
            synthetic = rows[rows.family == "synthetic"]
            row[1].scatter(synthetic.scenario, synthetic.roc_auc, color="tab:purple")
        row[0].set(xticks=k_values, ylabel=f"{model}\nROC-AUC", xlabel="Minimum group size k")
    axes[0, 0].set_title("Microaggregation")
    axes[0, 0].legend(fontsize=8)
    if has_synthetic:
        axes[0, 1].set_title("Synthetic training sets (no k)")
    n_test = int(test["n_test"].iloc[0])  # every row is scored on the same test split
    fig.suptitle(f"{name.capitalize()} predictive utility on the same {n_test} original test rows")
    return fig


def save_microaggregation_bars(test, cfg):
    """Save paired original vs anonymized test AUC bars: one row per family, one column per k."""
    classifiers = {"dummy": "Dummy", "logistic": "Logistic\nRegression", "forest": "Random\nForest"}
    auc = test.pivot(index="scenario", columns="model", values="roc_auc")
    positions = np.arange(len(classifiers))
    families, k_values = microaggregation_layout(test)
    fig, axes = plt.subplots(
        len(families),
        len(k_values),
        figsize=(4 * len(k_values), 3 * len(families)),  # Cleveland 2 x 3 -> (12, 6)
        sharex=True,
        sharey=True,
        layout="constrained",
        squeeze=False,
    )
    for family, row in zip(families, axes, strict=True):
        label = FAMILY_LABELS.get(family, family)
        for k, ax in zip(k_values, row, strict=True):
            scenario = f"{family}_k{k}"
            if scenario not in auc.index:
                ax.axis("off")  # this (family, k) pair was not released
                continue
            before = ax.bar(
                positions - 0.19,
                auc.loc["original", list(classifiers)],
                0.36,
                color="#3478C0",
                label="Original",
            )
            after = ax.bar(
                positions + 0.19,
                auc.loc[scenario, list(classifiers)],
                0.36,
                color="#268261",
                label="Anonymized",
            )
            for bars in (before, after):
                ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=8)
            ax.set(
                title=f"{label} · k={k}",
                xticks=positions,
                xticklabels=list(classifiers.values()),
                ylim=(0, 1.05),
                yticks=[0, 0.25, 0.50, 0.75, 1],
            )
            ax.tick_params(axis="x", length=0, labelbottom=True)
            ax.set_axisbelow(True)
            ax.grid(axis="y", alpha=0.25, linestyle="--")
        row[0].set_ylabel("Test ROC-AUC")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False)
    title = cfg["name"].capitalize()
    fig.suptitle(f"{title}: training before vs after anonymization · same original test rows")
    path = save_figure(fig, output_dirs(cfg)["figures"] / "utility" / "test_pre_post_auc.png")
    plt.close(fig)
    return path


def run_comparison(cfg, settings):
    """Refit each scenario; export aggregate validation/test scores and signed differences.

    `settings` is the prediction config. Optional keys: `releases` (list of release
    names, default DEFAULT_RELEASES) and `released_dir` (default data/anonymized).
    """
    names = settings.get("releases", DEFAULT_RELEASES)
    released_dir = settings.get("released_dir", DEFAULT_RELEASED_DIR)
    splits, releases = load_batch(cfg, names, released_dir)
    label = binary_target(cfg)  # num_bin for Cleveland, cardio for Ulianova
    audit = training_audit(releases, label)
    outputs = []
    predictions = {}
    holdout = splits["test"]
    if set(holdout[label]) != {0, 1}:
        raise ValueError("The original test split must contain both classes")
    x_test = features(holdout, cfg)
    for name, (_, _, train) in releases.items():
        models = fit_models(train, cfg, settings)
        for model in ("logistic", "forest"):
            pipeline = models[model]
            positive = list(pipeline.classes_).index(1)
            predictions[name, model] = holdout[[label]].assign(
                score=pipeline.predict_proba(x_test)[:, positive]
            )
        for split in ("val", "test"):
            scores = evaluate_split(models, splits[split], cfg, split)
            outputs.append(scores.assign(scenario=name))
    scores = pd.concat(outputs, ignore_index=True).rename(columns={"recall": "sensitivity"})
    reference = scores[scores.scenario == "original"].set_index(["split", "model"])[METRICS]
    scores = scores.join(reference.add_suffix("_original"), on=["split", "model"])
    for metric in METRICS:
        scores[f"delta_{metric}"] = scores[metric] - scores.pop(f"{metric}_original")
    scores = audit.merge(scores, on="scenario", validate="one_to_many")
    dirs = output_dirs(cfg)
    directory = dirs["tables"] / "utility"
    save_table(audit, directory / "training_audit.csv")
    validation = scores[scores.split == "val"].rename(columns={"n": "n_val"})
    test = scores[scores.split == "test"].rename(columns={"n": "n_test"})
    test = add_test_intervals(test, predictions, settings["bootstrap"], label)
    save_table(validation, directory / "val_comparison.csv")
    save_table(test, directory / "test_comparison.csv")
    fig = plot_utility(test, cfg["name"])
    path = save_figure(fig, dirs["figures"] / "utility" / "test_roc_auc.png")
    plt.close(fig)
    return audit, test, path


# --- Privacy-utility trade-off --------------------------------------------------------------

TRADEOFF_MODELS = {"logistic": "Logistic regression", "forest": "Random forest"}
# One fixed colour per microaggregation family (first two slots of a colour-blind-checked
# palette) plus a second encoding (marker shape), so the families never rely on colour alone.
TRADEOFF_STYLE = {"kmeans": ("#257de0", "o"), "mdav": ("#f47230", "s")}
# Where the k label goes: K-means below the lower end of its interval, MDAV above the upper
# end, so the labels of close points of the two families never cover a point or each other.
TRADEOFF_LABEL_SIDE = {"kmeans": "below", "mdav": "above"}
MIN_SPEARMAN_POINTS = 5  # fewer comparable releases than this: no rank correlation
# Attack columns carried into the trade-off table (the synthetic ones stay for display only).
ATTACK_COLUMNS = ("n_targets", "reid_rate", "mia_auc", "mia_auc_std", "exact_copies_train",
                  "people_copied", "exact_copies_test")


def load_attack_summary(cfg):
    """Read attack_summary.csv written by anonml-attack for this dataset (one row per release)."""
    return pd.read_csv(output_dirs(cfg)["tables"] / "attacks" / "attack_summary.csv")


def privacy_utility_table(test, attacks):
    """Join each release's test ROC-AUC change with its re-identification risk.

    `test` is the test table of run_comparison (unrounded); `attacks` is attack_summary.csv.
    One row per (scenario, classifier), logistic and forest only. Columns:
      reid_rate         mean probability of re-identification of the linkage attack (the
                        attacker knows the real quasi-identifiers of every train person).
                        Only the original train and the microaggregated releases have it:
                        the attack needs row_id to score, and synthetic rows have none.
      auc_loss          ROC-AUC of the same classifier trained on the original train minus
                        ROC-AUC trained on the release, both on the same original test rows.
                        Negative = the release ranked the test patients better.
      loss_ci_low/high  the 95% paired-bootstrap interval of the AUC change, sign flipped
                        (test-sample uncertainty only; NaN for the original).
      comparable        True if the risk was measured with the same attack on the same
                        people as the original; otherwise excluded_reason says why.
    """
    rows = test[test.model.isin(list(TRADEOFF_MODELS))].copy()
    original_auc = rows[rows.scenario.eq("original")].set_index("model")["roc_auc"]
    rows["roc_auc_original"] = rows.model.map(original_auc)
    rows["auc_loss"] = rows.roc_auc_original - rows.roc_auc
    # Same number as run_comparison's delta, with the opposite sign (sanity check).
    np.testing.assert_allclose(rows.auc_loss, -rows.delta_roc_auc, rtol=0, atol=1e-12)
    rows["loss_ci_low"] = -rows.delta_auc_ci_high
    rows["loss_ci_high"] = -rows.delta_auc_ci_low

    risk = attacks.set_index("released")[[c for c in ATTACK_COLUMNS if c in attacks]]
    rows = rows.join(risk, on="scenario")
    reference = risk["n_targets"].get("original", np.nan)
    reasons = []
    for row in rows.itertuples():
        if row.family == "synthetic":
            reasons.append("synthetic: no linkage attack (no row_id to score); "
                           "see the membership metrics instead")
        elif pd.isna(row.reid_rate):
            reasons.append("no attack result for this release")
        elif row.n_targets != reference or row.n_targets != row.n_train:
            reasons.append("attacked on a different set of people than the original")
        else:
            reasons.append("")
    rows["excluded_reason"] = reasons
    rows["comparable"] = rows.excluded_reason.eq("")
    columns = ["scenario", "family", "k", "model", "n_train", "n_test", "reid_rate",
               "roc_auc_original", "roc_auc", "auc_loss", "loss_ci_low", "loss_ci_high",
               *[c for c in ATTACK_COLUMNS if c in rows and c not in ("reid_rate",)],
               "comparable", "excluded_reason"]
    return rows[columns].reset_index(drop=True)


def exploratory_spearman(table, model, min_points=MIN_SPEARMAN_POINTS):
    """Descriptive Spearman rho between risk and loss over the comparable releases.

    The original is left out (its loss is 0 by definition, not a measurement). Returns
    None with fewer than `min_points` releases or fewer than 3 distinct values on either
    axis. No p-value: the releases are built from the same people and are not independent.
    """
    rows = table[table.model.eq(model) & table.comparable & table.scenario.ne("original")]
    if len(rows) < min_points or rows.reid_rate.nunique() < 3 or rows.auc_loss.nunique() < 3:
        return None
    return {"rho": float(spearmanr(rows.reid_rate, rows.auc_loss).statistic), "n": len(rows)}


def save_privacy_utility_plot(table, cfg):
    """Risk (x) against ROC-AUC loss (y), one panel per classifier, comparable rows only.

    Vertical bars: 95% paired-bootstrap interval of the loss; a point without a bar is a
    point estimate. Synthetic releases are not drawn (their risk is not the same attack).
    """
    fig, axes = plt.subplots(1, len(TRADEOFF_MODELS), figsize=(11, 5), sharex=True,
                             sharey=True, layout="constrained")
    for ax, (model, title) in zip(axes, TRADEOFF_MODELS.items(), strict=True):
        rows = table[table.model.eq(model) & table.comparable]
        ax.axhline(0, color="#666666", linewidth=1, linestyle="--", zorder=1)
        for family, (color, marker) in TRADEOFF_STYLE.items():
            group = rows[rows.family.eq(family)].sort_values("k")
            if group.empty:
                continue
            ci = group.dropna(subset=["loss_ci_low", "loss_ci_high"])
            ax.errorbar(ci.reid_rate, ci.auc_loss,
                        yerr=[ci.auc_loss - ci.loss_ci_low, ci.loss_ci_high - ci.auc_loss],
                        fmt="none", ecolor=color, elinewidth=1.5, capsize=3, alpha=0.6,
                        zorder=2)
            ax.scatter(group.reid_rate, group.auc_loss, s=64, color=color, marker=marker,
                       edgecolors="white", linewidths=2, zorder=3,
                       label=FAMILY_LABELS.get(family, family))
            below = TRADEOFF_LABEL_SIDE.get(family, "above") == "below"
            for row in group.itertuples():
                end = row.loss_ci_low if below else row.loss_ci_high
                end = row.auc_loss if pd.isna(end) else end      # no interval: at the point
                ax.annotate(f"k={int(row.k)}", (row.reid_rate, end),
                            xytext=(0, -5 if below else 5), textcoords="offset points",
                            ha="center", va="top" if below else "bottom", fontsize=8,
                            color="#191919")
        original = rows[rows.scenario.eq("original")]
        ax.scatter(original.reid_rate, original.auc_loss, s=160, marker="*", color="#191919",
                   edgecolors="white", linewidths=1, zorder=3,
                   label="Original training (reference, loss 0 by definition)")
        stats = exploratory_spearman(table, model)
        note = ("Spearman ρ = {rho:+.2f} (n = {n} microaggregated releases)\n"
                "descriptive only: the releases share the same people".format(**stats)
                if stats else "Spearman not computed:\ntoo few comparable releases")
        # Under the panel title, outside the data area, so it never covers a point or bar.
        ax.text(0.5, 1.015, note, transform=ax.transAxes, ha="center", va="bottom",
                fontsize=8, color="#666666")
        # Log scale: the releases (about 5-30 %) are spread out instead of being squeezed
        # against the original (about 90 %); equal distances mean equal ratios of risk.
        ax.set_xscale("log")
        ax.set_title(title, pad=30)
        ax.set(xlim=(0.04, 1), xticks=[0.05, 0.1, 0.2, 0.5, 1],
               xlabel="Re-identification risk under the linkage attack (log scale)\n"
                      "(lower = fewer people re-identified by this attack)")
        ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_axisbelow(True)
        ax.grid(alpha=0.25, linestyle="--")
    axes[0].set_ylabel("Utility loss = original − anonymized test ROC-AUC\n"
                       "(above 0 = worse ranking after anonymizing)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=len(labels), frameon=False)
    n_test = int(table["n_test"].iloc[0])
    fig.suptitle(f"{cfg['name'].capitalize()}: re-identification risk vs predictive utility "
                 f"of microaggregation · same {n_test} original test rows · "
                 "bars = 95% paired bootstrap")
    path = save_figure(fig, output_dirs(cfg)["figures"] / "utility" / "test_privacy_utility.png")
    plt.close(fig)
    return path
