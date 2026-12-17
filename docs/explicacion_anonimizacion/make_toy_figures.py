"""Didactic figures for docs/EXPLICACION_ANONIMIZACION.md (not part of the pipeline).

Uses the real functions of src/anonml/anonymization on small made-up data, so the
figures show exactly what the code does. Run from the repository root:

    python docs/explicacion_anonimizacion/make_toy_figures.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from anonml.anonymization.base import enforce_min_group_size, fit_scaler, scale
from anonml.anonymization.kmeans_microagg import kmeans, kmeans_microaggregation, kmeans_plus_plus, lloyd

OUT = Path(__file__).parent / "img"
COLORS = ["#2a78d6", "#f07c2f", "#18a878", "#c63d8f", "#7f62c3", "#8c8c8c"]

# --- 1. Toy example: 10 made-up patients, QIs age, sex, chol, k = 3 ---------------------
toy = pd.DataFrame({
    "row_id": range(1, 11),
    "age": [35, 38, 41, 52, 55, 57, 60, 63, 66, 70],
    "sex": [0, 0, 1, 1, 1, 0, 1, 1, 0, 1],
    "chol": [180, 195, 210, 240, 250, 230, 300, 280, 260, 320],
    "num": [0, 0, 0, 1, 0, 1, 2, 1, 0, 3],
})
qi, categorical, k = ["age", "sex", "chol"], ["sex"], 3
Z = scale(toy[qi].to_numpy(float), *fit_scaler(toy[qi].to_numpy(float)))
before = kmeans(Z, len(toy) // k, seed=42)["labels"]
anonymized, after, _ = kmeans_microaggregation(toy, qi, categorical, k, seed=42)

fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, labels, title in ((axes[0], before, "K-means (n // k = 3 clusters)"),
                          (axes[1], after, "After merging groups < k")):
    for g in np.unique(labels):
        m = labels == g
        for sex, marker in ((0, "o"), (1, "s")):
            mm = m & (toy["sex"].to_numpy() == sex)
            ax.scatter(toy["age"][mm], toy["chol"][mm], color=COLORS[g], marker=marker, s=70,
                       edgecolor="white", zorder=2)
        ax.annotate(f"size {m.sum()}", (toy["age"][m].mean() - 4, toy["chol"][m].mean() + 18),
                    color=COLORS[g], ha="center", fontsize=9,
                    bbox=dict(boxstyle="round", fc="white", ec="none", alpha=0.8))
    for i, r in toy.iterrows():
        ax.annotate(str(r["row_id"]), (r["age"] + 0.8, r["chol"] - 9), fontsize=8, color="#555")
    ax.set(title=title, xlabel="age (years)")
axes[0].set_ylabel("chol (mg/dl)")
for g in np.unique(after):
    m = after == g
    axes[1].scatter(anonymized["age"][m].iloc[0], anonymized["chol"][m].iloc[0], marker="x",
                    s=120, color="black", zorder=3)
axes[1].scatter([], [], marker="x", color="black", label="released value (mean)")
axes[1].scatter([], [], marker="o", color="grey", label="sex = 0")
axes[1].scatter([], [], marker="s", color="grey", label="sex = 1")
axes[1].legend(fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(OUT / "toy_kmeans_microagregacion.png", dpi=130)

# --- 2. Lloyd's algorithm step by step on 2D blobs ----------------------------------------
rng = np.random.default_rng(0)
centers = np.array([[0, 0], [4, 1], [1.5, 4]])
X = np.vstack([c + rng.normal(scale=0.8, size=(25, 2)) for c in centers])
start = kmeans_plus_plus(X, 3, np.random.default_rng(1))
steps = [("k-means++ start", start, None)]
for it in (1, 2):
    run = lloyd(X, start, max_iter=it)
    steps.append((f"after {it} iteration{'s' if it > 1 else ''}", run["centroids"], run))
final = lloyd(X, start)
steps.append((f"converged ({final['n_iter']} iterations)", final["centroids"], final))

fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), sharex=True, sharey=True)
for ax, (title, cents, run) in zip(axes, steps):
    d2 = ((X[:, None, :] - cents[None]) ** 2).sum(axis=2)
    labels = d2.argmin(axis=1)
    inertia = d2.min(axis=1).sum()
    ax.scatter(X[:, 0], X[:, 1], c=[COLORS[l] for l in labels], s=22, edgecolor="white")
    ax.scatter(cents[:, 0], cents[:, 1], marker="X", s=160, c=COLORS[:3], edgecolor="black")
    ax.set(title=f"{title}\ninertia = {inertia:.1f}")
fig.tight_layout()
fig.savefig(OUT / "lloyd_paso_a_paso.png", dpi=130)
print("toy labels before merge:", before, "after:", after)
print("lloyd inertias:", [round(float(((X[:, None] - c[None]) ** 2).sum(2).min(1).sum()), 2)
                          for _, c, _ in steps])
