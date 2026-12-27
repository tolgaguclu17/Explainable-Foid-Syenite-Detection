import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


def scores(df: pd.DataFrame) -> dict[str, float]:
    y, p = df.label, df.pred
    return {
        "accuracy": accuracy_score(y, p),
        "precision": precision_score(y, p, zero_division=0),
        "recall": recall_score(y, p, zero_division=0),
        "macro_f1": f1_score(y, p, average="macro"),
        "mcc": matthews_corrcoef(y, p),
        "roc_auc": roc_auc_score(y, df.prob),
    }


def bootstrap(
    a: pd.DataFrame, repeats: int, seed: int, b: pd.DataFrame | None = None
) -> np.ndarray:
    """Resample sections within each class, using the same fields of view for both models."""
    rng = np.random.default_rng(seed)
    strata = [
        list(frame.groupby("thin_section_id").groups.values())
        for _, frame in a.groupby("label")
    ]
    values = []
    for _ in range(repeats):
        idx = np.concatenate(
            [
                groups[i]
                for groups in strata
                for i in rng.integers(len(groups), size=len(groups))
            ]
        )
        sample = a.loc[idx]
        score = f1_score(sample.label, sample.pred, average="macro")
        if b is not None:
            score -= f1_score(sample.label, b.loc[idx, "pred"], average="macro")
        values.append(score)
    return np.percentile(values, [2.5, 97.5])


def mcnemar(a: pd.DataFrame, b: pd.DataFrame) -> tuple[int, int, float]:
    """Run a two-sided exact McNemar test on section-level mean probabilities."""

    def correct(df: pd.DataFrame) -> pd.Series:
        sections = df.groupby("thin_section_id").agg({"label": "first", "prob": "mean"})
        return (sections.prob >= 0.5) == sections.label

    x, y = correct(a), correct(b)
    n, m = int((x & ~y).sum()), int((~x & y).sum())
    return n, m, binomtest(n, n + m).pvalue if n + m else 1.0
