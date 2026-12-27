import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def assign_folds(df: pd.DataFrame, n: int, seed: int) -> np.ndarray:
    groups = df.thin_section_id
    if df.groupby("thin_section_id").label.nunique().max() != 1:
        raise ValueError("A thin section has conflicting labels.")
    counts = df.drop_duplicates("thin_section_id").label.value_counts()
    if n < 3 or len(counts) != 2 or counts.min() < n:
        raise ValueError("Use at least three folds and one section per class per fold.")
    # SGKF approximates class balance. Check the section counts separately.
    for attempt in range(100):
        splitter = StratifiedGroupKFold(n, shuffle=True, random_state=seed + attempt)
        folds = np.full(len(df), -1)
        for k, (_, test) in enumerate(splitter.split(df, df.label, groups=groups)):
            folds[test] = k
        sections = df.assign(fold=folds).drop_duplicates("thin_section_id")
        table = pd.crosstab(sections.fold, sections.label)
        if len(table) == n and (table.max() - table.min()).max() <= 1:
            if (
                df.assign(fold=folds).groupby("thin_section_id").fold.nunique().max()
                != 1
            ):
                raise RuntimeError("A thin section appears in multiple folds.")
            return folds
    raise ValueError("Could not balance sections across folds. Check the FOV counts.")
