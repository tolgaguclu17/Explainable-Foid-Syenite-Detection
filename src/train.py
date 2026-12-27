import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader

from .data.dataset import Pairs, metadata
from .data.splits import assign_folds
from .models.factory import build
from .utils.seed import set_seed


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: str) -> np.ndarray:
    model.eval()
    return torch.cat(
        [model(p.to(device), x.to(device)).sigmoid().cpu() for p, x, _ in loader]
    ).numpy()


def fit(cfg: dict, df: pd.DataFrame, k: int, device: str) -> pd.DataFrame:
    seed = cfg["seed"] + k
    set_seed(seed)
    validation = (k + 1) % cfg["n_splits"]
    test = df[df.fold == k].copy()
    val = df[df.fold == validation]
    train = df[~df.fold.isin([k, validation])]

    def loader(frame: pd.DataFrame, augment: bool = False) -> DataLoader:
        dataset = Pairs(Path(cfg["data"]), frame, cfg["img_size"], augment, seed)
        return DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=augment)

    training, valid = loader(train, True), loader(val)
    model = build(cfg).to(device)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg["lr"],
        weight_decay=cfg["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg["epochs"])
    loss = nn.BCEWithLogitsLoss()
    smooth = cfg["label_smoothing"]
    checkpoint = Path(cfg["output"]) / f"best_fold_{k}.pt"
    best, stale = -1.0, 0
    for epoch in range(cfg["epochs"]):
        model.train()
        if cfg["freeze_backbone"]:
            model.eval()
            model.head.train()
        for p, x, y in training:
            optimizer.zero_grad(set_to_none=True)
            logits = model(p.to(device), x.to(device))
            target = y.to(device).float() * (1 - smooth) + smooth / 2
            loss(logits, target).backward()
            optimizer.step()
        scheduler.step()
        score = f1_score(
            val.label, predict(model, valid, device) >= 0.5, average="macro"
        )
        print(f"fold={k} epoch={epoch + 1} val_macro_f1={score:.4f}", flush=True)
        if score > best:
            best, stale = score, 0
            torch.save(model.state_dict(), checkpoint)
        else:
            stale += 1
            if stale >= cfg["patience"]:
                break
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    test["prob"] = predict(model, loader(test), device)
    test["pred"] = (test.prob >= 0.5).astype(int)
    return test


def main(path: Path) -> None:
    cfg = yaml.safe_load(path.read_text())
    df = metadata(Path(cfg["data"]))
    df["fold"] = assign_folds(df, cfg["n_splits"], cfg["seed"])
    out = Path(cfg["output"])
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    results = [fit(cfg, df, k, device) for k in range(cfg["n_splits"])]
    pd.concat(results).sort_index().to_csv(out / "oof_predictions.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    main(parser.parse_args().config)
