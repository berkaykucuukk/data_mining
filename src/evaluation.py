"""
Shared evaluation protocol. Every member's notebook imports it, so that all
paths use the same split, folds, metrics and scoring code.
"""
import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import average_precision_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit

from src.preprocessing import RANDOM_STATE, SPLIT

PRIMARY = "PR-AUC"
METRICS = ["PR-AUC", "ROC-AUC", "F1", "Recall"]


def get_cv(n_splits=5):
    """Folds that match the train/test split chosen in src/preprocessing.py."""
    if SPLIT == "chronological":
        return TimeSeriesSplit(n_splits=n_splits)
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)


def score(y_true, prob, threshold=0.5):
    pred = prob >= threshold
    return {
        "PR-AUC": average_precision_score(y_true, prob),
        "ROC-AUC": roc_auc_score(y_true, prob),
        "F1": f1_score(y_true, pred, zero_division=0),
        "Recall": recall_score(y_true, pred, zero_division=0),
    }


def evaluate(name, features, pipe, X, y, n_train_sample=10_000):
    """
    Cross-validates a pipeline and returns one row of the comparison table.
    The training score uses a random sample of each training fold (k-NN is slow).
    """
    rng = np.random.default_rng(RANDOM_STATE)
    pipe = clone(pipe).set_params(memory=None)  # no cache, so the time is the full fitting time
    folds, train_scores, times, sizes = [], [], [], []
    for fit_idx, val_idx in get_cv().split(X, y):
        start = time.perf_counter()
        fitted = clone(pipe).fit(X.iloc[fit_idx], y.iloc[fit_idx])
        times.append(time.perf_counter() - start)
        folds.append(score(y.iloc[val_idx], fitted.predict_proba(X.iloc[val_idx])[:, 1]))
        sample = rng.choice(fit_idx, size=min(n_train_sample, len(fit_idx)), replace=False)
        train_scores.append(score(y.iloc[sample], fitted.predict_proba(X.iloc[sample])[:, 1])[PRIMARY])
        sizes.append(fitted[-1].n_features_in_)
    folds = pd.DataFrame(folds)
    row = {"model": name, "features": features, "n_features": f"{min(sizes)}-{max(sizes)}" if min(sizes) != max(sizes) else str(sizes[0])}
    for m in METRICS:
        row[m], row[m + " sd"] = folds[m].mean(), folds[m].std(ddof=0)
    row["train PR-AUC"] = np.mean(train_scores)
    row["gap"] = row["train PR-AUC"] - row[PRIMARY]
    row["fit time (s)"] = np.mean(times)
    return row


def comparison_table(rows, test_rows=None):
    """Formats the rows as mean ± sd and marks the best value of each metric with *."""
    df = pd.DataFrame(rows)
    out = df[["model", "features", "n_features"]].copy()
    for m in METRICS:
        best = df[m].max()
        out[m] = [f"{a:.3f} ± {b:.3f}{' *' if a == best else ''}" for a, b in zip(df[m], df[m + " sd"])]
    out["train-CV gap"] = df["gap"].round(3)
    out["fit time (s)"] = df["fit time (s)"].round(1)
    for m in METRICS:
        out["test " + m] = [
            f"{test_rows[(a, b)][m]:.3f}" if test_rows and (a, b) in test_rows else "-"
            for a, b in zip(df["model"], df["features"])
        ]
    return out


def smallest_good_enough(rows, n_splits=5):
    """
    One-standard-error rule: the smallest subset whose mean PR-AUC is within one
    standard error of the best one. `rows` must be sorted from small to large.
    """
    best = max(rows, key=lambda r: r[PRIMARY])
    limit = best[PRIMARY] - best[PRIMARY + " sd"] / np.sqrt(n_splits)
    return next(i for i, r in enumerate(rows) if r[PRIMARY] >= limit)


def mi_score(X, y, n_sample=10_000):
    """Mutual information on a fixed-size random sample of the training fold."""
    X, y = np.asarray(X), np.asarray(y)
    idx = np.random.default_rng(RANDOM_STATE).choice(len(X), size=min(n_sample, len(X)), replace=False)
    return mutual_info_classif(X[idx], y[idx], random_state=RANDOM_STATE)
