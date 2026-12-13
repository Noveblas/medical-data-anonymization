"""Compare fixed baseline pipelines on one delivered Cleveland batch."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from anonml.config import output_dirs, resolve_path
from anonml.prediction.evaluate import evaluate_split
from anonml.prediction.models import features
from anonml.prediction.train import fit_models
from anonml.utility.bootstrap import add_test_intervals
from anonml.utils.io import save_figure, save_table

METRICS = ["roc_auc", "accuracy", "f1", "precision", "sensitivity", "specificity"]
SYNTHETIC = ("tabpfn", "qwen_a", "qwen_b", "qwen_c")


def read_frame(path, cfg, *, require_id):
    """Read by column name, separating traceability from clinical content."""
    frame = pd.read_csv(path)
    if require_id and "row_id" not in frame:
        raise ValueError(f"{path.name}: missing row_id")
    if "row_id" in frame:
        frame = frame.set_index("row_id")
        if require_id and (frame.index.hasnans or not frame.index.is_unique):
            raise ValueError(f"{path.name}: missing or duplicate row_id")
    columns = cfg["columns"] + ["num_bin"]
    if set(frame.columns) != set(columns):
        raise ValueError(f"{path.name}: unexpected schema: {set(columns) ^ set(frame.columns)}")
    frame = frame[columns].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError(f"{path.name}: missing or infinite value")
    for col, allowed in cfg["allowed_values"].items():
        if not frame[col].isin(allowed).all():
            raise ValueError(f"{path.name}: invalid codes in {col}")
    if set(frame.num_bin) != {0, 1} or not frame.num_bin.eq(frame.num.gt(0)).all():
        raise ValueError(f"{path.name}: invalid or inconsistent labels or missing class")
    return frame


def load_batch(cfg):
    """Validate the delivered splits and all ten releases without regenerating data."""
    directory = output_dirs(cfg)["processed"]
    splits = {}
    seen = set()
    for name, size in (("train", 212), ("val", 45), ("test", 46)):
        frame = read_frame(directory / f"{name}.csv", cfg, require_id=True)
        if len(frame) != size or seen.intersection(frame.index):
            raise ValueError(f"{name}: wrong Cleveland split size or overlapping row_id")
        seen.update(frame.index)
        splits[name] = frame
    train = splits["train"]
    releases = {"original": ("original", None, train)}
    directory = resolve_path("data/anonymized") / cfg["name"]
    unchanged = train.columns.difference(cfg["quasi_identifiers"])
    for family in ("kmeans", "mdav"):
        for k in (3, 5, 10):
            name = f"{family}_k{k}"
            frame = read_frame(directory / f"{name}.csv", cfg, require_id=True)
            a, b = frame[unchanged].sort_index(), train[unchanged].sort_index()
            if not a.index.equals(b.index) or not np.array_equal(a.to_numpy(), b.to_numpy()):
                raise ValueError(f"{name}: row_id, labels or non-anonymized values differ")
            releases[name] = (family, k, frame)
    for name in SYNTHETIC:
        frame = read_frame(directory / f"{name}.csv", cfg, require_id=False)
        releases[name] = ("synthetic", None, frame)
    return splits, releases


def training_audit(releases):
    """Count complete clinical rows, including labels, ignoring index and column order."""
    train = releases["original"][2]
    reference = pd.MultiIndex.from_frame(train)
    rows = []
    for name, (family, k, frame) in releases.items():
        keys = pd.MultiIndex.from_frame(frame[train.columns])
        matches = keys.isin(reference)
        positives = int(frame.num_bin.sum())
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


def plot_utility(test):
    """Show test ROC-AUC against each model's freshly computed original reference."""
    fig, axes = plt.subplots(3, 2, figsize=(10, 8), sharey=True, layout="constrained")
    for (model, rows), (left, right) in zip(test.groupby("model", sort=False), axes, strict=True):
        original = rows.loc[rows.scenario == "original", "roc_auc"].item()
        for ax in (left, right):
            ax.axhline(original, color="0.35", linestyle="--", label="Original")
        for family, marker in (("kmeans", "o"), ("mdav", "s")):
            group = rows[rows.family == family].sort_values("k")
            left.plot(group.k, group.roc_auc, marker=marker, label=family)
        synthetic = rows[rows.family == "synthetic"]
        right.scatter(synthetic.scenario, synthetic.roc_auc, color="tab:purple")
        left.set(xticks=[3, 5, 10], ylabel=f"{model}\nROC-AUC", xlabel="Minimum group size k")
    axes[0, 0].set_title("Microaggregation")
    axes[0, 0].legend(fontsize=8)
    axes[0, 1].set_title("Synthetic training sets (no k)")
    fig.suptitle("Cleveland predictive utility on the same 46 original test rows")
    return fig


def save_microaggregation_bars(test, cfg):
    """Save paired original vs anonymized test AUC bars for all six releases."""
    classifiers = {"dummy": "Dummy", "logistic": "Logistic\nRegression", "forest": "Random\nForest"}
    auc = test.pivot(index="scenario", columns="model", values="roc_auc")
    positions = np.arange(len(classifiers))
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True, sharey=True, layout="constrained")
    for family, label, row in zip(("kmeans", "mdav"), ("K-means", "MDAV"), axes, strict=True):
        for k, ax in zip((3, 5, 10), row, strict=True):
            scenario = f"{family}_k{k}"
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
    fig.suptitle("Cleveland: training before vs after anonymization · same original test rows")
    path = save_figure(fig, output_dirs(cfg)["figures"] / "utility" / "test_pre_post_auc.png")
    plt.close(fig)
    return path


def run_comparison(cfg, settings):
    """Refit each scenario; export aggregate validation/test scores and signed differences."""
    splits, releases = load_batch(cfg)
    audit = training_audit(releases)
    outputs = []
    predictions = {}
    holdout = splits["test"]
    if holdout.num_bin.value_counts().to_dict() != {0: 25, 1: 21}:
        raise ValueError("Expected 25 negatives and 21 positives in the original Cleveland test")
    x_test = features(holdout, cfg)
    for name, (_, _, train) in releases.items():
        models = fit_models(train, cfg, settings)
        for model in ("logistic", "forest"):
            pipeline = models[model]
            positive = list(pipeline.classes_).index(1)
            predictions[name, model] = holdout[["num_bin"]].assign(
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
    test = add_test_intervals(test, predictions, settings["bootstrap"])
    save_table(validation, directory / "val_comparison.csv")
    save_table(test, directory / "test_comparison.csv")
    fig = plot_utility(test)
    path = save_figure(fig, dirs["figures"] / "utility" / "test_roc_auc.png")
    plt.close(fig)
    return audit, test, path
