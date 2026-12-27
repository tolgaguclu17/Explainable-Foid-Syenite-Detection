import argparse
from pathlib import Path

import pandas as pd
import yaml
from sklearn.metrics import confusion_matrix

from .utils.metrics import bootstrap, mcnemar, scores


def load(run: Path) -> pd.DataFrame:
    df = (
        pd.read_csv(
            run / "oof_predictions.csv",
            dtype={"pair_id": str, "thin_section_id": str},
            keep_default_na=False,
        )
        .set_index("pair_id", verify_integrity=True)
        .sort_index()
    )
    if not df.prob.between(0, 1).all() or not (df.pred == (df.prob >= 0.5)).all():
        raise ValueError("Invalid probability or prediction")
    if (df.groupby("thin_section_id")[["fold", "label"]].nunique() != 1).any().any():
        raise ValueError("Inconsistent fold or label within a thin section")
    return df


def evaluate(run: Path, other: Path | None) -> None:
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    a = load(run)
    results = pd.DataFrame({k: scores(g) for k, g in a.groupby("fold")}).T
    results.to_csv(run / "fold_metrics.csv", index_label="fold")
    print(results.round(4))
    for key in results:
        print(f"{key}: {results[key].mean():.4f} ± {results[key].std():.4f}")
    print("OOF", scores(a))
    print("Confusion matrix (rows are true labels)", confusion_matrix(a.label, a.pred))
    args = cfg["bootstrap"], cfg["seed"]
    print("OOF macro-F1 95% CI", bootstrap(a, *args))
    if other:
        b = load(other)
        keys = ["thin_section_id", "label", "fold", "ppl_path", "xpl_path"]
        if not a[keys].equals(b[keys]):
            raise ValueError("OOF pairs, labels or folds do not match.")
        print(
            "Section-level McNemar test (only A correct, only B correct, p-value)",
            mcnemar(a, b),
        )
        print(
            "Macro-F1 A−B",
            scores(a)["macro_f1"] - scores(b)["macro_f1"],
            "95% CI",
            bootstrap(a, *args, b=b),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--other", type=Path)
    evaluate(**vars(parser.parse_args()))
