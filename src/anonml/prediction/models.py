"""Feature selection and fresh pipelines shared by all training scenarios."""

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def features(frame, cfg):
    """Select only configured medical predictors, keeping row_id as the index."""
    columns = cfg["numeric"] + cfg["categorical"]
    if {"num", "num_bin", "row_id"}.intersection(columns):
        raise ValueError("Targets and row_id cannot be configured as predictors")
    if "row_id" in frame.columns:
        frame = frame.set_index("row_id")
    return frame.loc[:, columns]


def build_models(cfg, settings):
    """Return one independent, unfitted preprocessing/classifier pipeline per model."""
    binary = [c for c in cfg["categorical"] if set(cfg["allowed_values"][c]) == {0, 1}]
    nominal = [c for c in cfg["categorical"] if c not in binary]
    classifiers = {
        "dummy": DummyClassifier,
        "logistic": LogisticRegression,
        "forest": RandomForestClassifier,
    }
    models = {}
    for name, classifier in classifiers.items():
        transform = ColumnTransformer(
            [
                (
                    "numeric",
                    StandardScaler() if name == "logistic" else "passthrough",
                    cfg["numeric"],
                ),
                ("binary", "passthrough", binary),
                ("category", OneHotEncoder(handle_unknown="ignore"), nominal),
            ],
            verbose_feature_names_out=False,
        )
        models[name] = Pipeline(
            [("transform", transform), ("model", classifier(**settings["models"][name]))]
        )
    return models
