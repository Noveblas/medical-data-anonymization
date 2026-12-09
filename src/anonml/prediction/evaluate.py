"""Aggregate evaluation and model interpretation in the original medical feature space."""

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from anonml.prediction.models import features


def evaluate_split(models, frame, cfg, split):
    """Return one aggregate row per model; tn/fp/fn/tp encode its confusion matrix."""
    x = features(frame, cfg)
    y = frame["num_bin"]
    rows = []
    for name, model in models.items():
        labels = model.predict(x)
        scores = model.predict_proba(x)[:, list(model.classes_).index(1)]
        tn, fp, fn, tp = confusion_matrix(y, labels, labels=[0, 1]).ravel()
        rows.append(
            {
                "model": name,
                "split": split,
                "n": len(y),
                "accuracy": accuracy_score(y, labels),
                "precision": precision_score(y, labels, zero_division=0),
                "recall": recall_score(y, labels),
                "specificity": tn / (tn + fp),
                "f1": f1_score(y, labels),
                "roc_auc": roc_auc_score(y, scores),
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "tp": tp,
            }
        )
    return pd.DataFrame(rows)


def interpret_validation(models, val, cfg, settings):
    """Return sorted validation AUC drops and signed training log-odds coefficients."""
    x = features(val, cfg)
    rows = []
    for name in ("logistic", "forest"):
        scores = permutation_importance(models[name], x, val["num_bin"], **settings["importance"])
        rows.append(
            pd.DataFrame(
                {
                    "model": name,
                    "feature": x.columns,
                    "mean": scores.importances_mean,
                    "std": scores.importances_std,
                }
            ).sort_values("mean", ascending=False)
        )
    pipeline = models["logistic"]
    coefficients = pd.DataFrame(
        {
            "term": pipeline["transform"].get_feature_names_out(),
            "coefficient": pipeline["model"].coef_[0],
        }
    )
    return pd.concat(rows, ignore_index=True), coefficients.sort_values("coefficient")


def validation_figures(models, val, cfg, importance):
    """Build validation confusion matrices, a common ROC plot and two importance plots."""
    figures = {}
    x, y = features(val, cfg), val["num_bin"]
    fig, roc = plt.subplots()
    figures["validation_roc"] = fig
    for name, model in models.items():
        fig, ax = plt.subplots()
        ConfusionMatrixDisplay.from_predictions(y, model.predict(x), labels=[0, 1], ax=ax)
        ax.set_title(f"Validation: {name}")
        figures[f"validation_confusion_{name}"] = fig
        RocCurveDisplay.from_estimator(model, x, y, ax=roc, name=name)
    roc.set_title("Validation ROC curves")
    for name, table in importance.groupby("model"):
        fig, ax = plt.subplots()
        table = table.sort_values("mean")
        ax.barh(table["feature"], table["mean"], xerr=table["std"])
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set(xlabel="Decrease in validation ROC-AUC (mean +/- SD)", title=name)
        figures[f"validation_importance_{name}"] = fig
    return figures
