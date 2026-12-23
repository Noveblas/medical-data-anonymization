"""Paired, class-stratified bootstrap for fixed-model differences in binary ROC-AUC."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from anonml.config import output_dirs
from anonml.utils.io import save_figure


def paired_auc_interval(original, scenario, *, n_repeats, seed, label="num_bin"):
    """Align test predictions by ID and return observed delta and percentile limits.

    `label` is the 0/1 label column of both frames (binary_target(cfg)); the other
    column is "score". The label name does not change the random draws.
    """
    for frame in (original, scenario):
        if not frame.index.is_unique or frame.index.hasnans:
            raise ValueError("Test row IDs must be unique and nonmissing")
    if not original.index.sort_values().equals(scenario.index.sort_values()):
        raise ValueError("Original and scenario must have exactly the same test row IDs")
    scenario = scenario.loc[original.index]
    labels = original[label]
    if not labels.eq(scenario[label]).all() or set(labels) != {0, 1}:
        raise ValueError("Test labels must agree by row ID and contain both binary classes")
    before = original["score"].to_numpy()
    after = scenario["score"].to_numpy()
    observed = roc_auc_score(labels, after) - roc_auc_score(labels, before)

    positive = np.flatnonzero(labels == 1)
    negative = np.flatnonzero(labels == 0)
    rng = np.random.default_rng(seed)
    pos_draws = rng.choice(positive, size=(n_repeats, len(positive)), replace=True)
    neg_draws = rng.choice(negative, size=(n_repeats, len(negative)), replace=True)

    def resampled_auc(scores):
        # AUC is the fraction of positive-negative pairs ranked correctly (half for ties).
        # Each slice is one resampled test. Both models receive the exact same row draws.
        pos = scores[pos_draws][:, :, None]
        neg = scores[neg_draws][:, None, :]
        return (pos > neg).mean(axis=(1, 2)) + 0.5 * (pos == neg).mean(axis=(1, 2))

    deltas = resampled_auc(after) - resampled_auc(before)
    lower, upper = np.percentile(deltas, [2.5, 97.5])
    return observed, lower, upper


def add_test_intervals(test, predictions, settings, label="num_bin"):
    """Attach 95% limits for non-original logistic/forest rows; leave controls blank.

    `settings` is the `bootstrap` block of the prediction config (n_repeats, seed);
    `label` is the name of the 0/1 label column in each prediction frame.
    """
    intervals = []
    for (scenario, model), frame in predictions.items():
        if scenario != "original":
            observed, lower, upper = paired_auc_interval(
                predictions["original", model], frame, **settings, label=label
            )
            intervals.append((scenario, model, observed, lower, upper))
    bounds = pd.DataFrame(
        intervals,
        columns=["scenario", "model", "observed", "delta_auc_ci_low", "delta_auc_ci_high"],
    )
    result = test.merge(bounds, on=["scenario", "model"], how="left", validate="one_to_one")
    observed = result.pop("observed").dropna()
    np.testing.assert_allclose(result.loc[observed.index, "delta_roc_auc"], observed, atol=1e-14)
    return result


def save_interval_plot(test, cfg):
    """Plot observed changes and pointwise intervals on a common ROC-AUC scale."""
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(10, 5), layout="constrained")
    for ax, model, title in zip(
        axes, ("logistic", "forest"), ("Logistic regression", "Random forest"), strict=True
    ):
        rows = test[test.model.eq(model) & test.delta_auc_ci_low.notna()].reset_index(drop=True)
        ax.axvline(0, color="0.35", linestyle="--", linewidth=1)
        for synthetic, label, color, marker in (
            (False, "Microaggregation", "#27659c", "o"),
            (True, "Synthetic", "#99522a", "D"),
        ):
            group = rows[rows.family.eq("synthetic") == synthetic]
            if group.empty:
                continue  # e.g. Ulianova has no synthetic releases: no empty legend entry
            ax.hlines(group.index, group.delta_auc_ci_low, group.delta_auc_ci_high, color=color)
            ax.scatter(group.delta_roc_auc, group.index, color=color, marker=marker, label=label)
        ax.set(
            yticks=rows.index,
            yticklabels=rows.scenario,
            title=title,
            xlabel="Test ROC-AUC change (scenario − original)",
        )
    axes[0].invert_yaxis()
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.07), ncols=2, frameon=False)
    path = save_figure(fig, output_dirs(cfg)["figures"] / "utility" / "test_delta_auc_ci.png")
    plt.close(fig)
    return path
