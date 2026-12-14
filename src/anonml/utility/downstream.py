"""Compare fixed baseline pipelines on one delivered batch (processed splits + releases).

The dataset (columns, binary target) comes from the data config and the list of
released training sets from the prediction config, so the same code runs for
Cleveland and for Ulianova.
"""

import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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
