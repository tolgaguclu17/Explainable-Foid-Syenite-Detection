"""Compute Grad-CAM for each branch using the positive class logit."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import yaml
from torch import Tensor

from .data.dataset import Pairs
from .evaluate import load
from .models.dual_stream import DualStream
from .models.factory import build


def cams(model: DualStream, p: Tensor, x: Tensor, swin: bool) -> list[np.ndarray]:
    branches = (model.ppl, model.xpl)
    features: list[Tensor] = []

    # Track gradients at the final spatial layer even when the backbone is frozen.
    def capture(module: torch.nn.Module, inputs: tuple, output: Tensor) -> None:
        features.append(output.requires_grad_(True))

    hooks = [
        (net.layers[-1] if swin else net.stages[-1]).register_forward_hook(capture)
        for net in branches
    ]
    try:
        logit = model(p[None], x[None])
        grads = torch.autograd.grad(logit.sum(), features)
    finally:
        for hook in hooks:
            hook.remove()
    maps = []
    for activation, grad in zip(features, grads):
        if swin:  # timm Swin: NHWC -> NCHW
            activation = activation.permute(0, 3, 1, 2)
            grad = grad.permute(0, 3, 1, 2)
        weights = grad.mean((2, 3), keepdim=True)
        heat = (activation.detach() * weights).sum(1).relu()[0].cpu().numpy()
        heat -= heat.min()
        maps.append(heat / max(float(heat.max()), 1e-12))
    return maps


def overlap(
    heat: np.ndarray, mask: np.ndarray, threshold: float
) -> tuple[float, float]:
    region = heat >= threshold
    union = np.count_nonzero(region | mask)
    iou = np.count_nonzero(region & mask) / union if union else np.nan
    hit = float(heat.max() > 0 and mask.flat[heat.argmax()]) if mask.any() else np.nan
    return iou, hit


def explain(run: Path) -> None:
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    if cfg["mode"] != "dual_stream":
        raise ValueError("Select dual_stream to generate maps for both branches.")
    model = build(cfg, restore=True).eval()
    out = run / "cam"
    out.mkdir(exist_ok=True)
    records = []
    for k, group in load(run).reset_index().groupby("fold"):
        model.load_state_dict(
            torch.load(run / f"best_fold_{k}.pt", map_location="cpu", weights_only=True)
        )
        dataset = Pairs(Path(cfg["data"]), group, cfg["img_size"])
        for i, row in dataset.frame.iterrows():
            p, x, _ = dataset[i]
            maps = cams(model, p, x, cfg["backbone"].startswith("swin"))
            mask = None
            if row.get("mask_path", ""):
                mask = cv2.imread(
                    str(dataset.root / row.mask_path), cv2.IMREAD_GRAYSCALE
                )
                if mask is None:
                    raise ValueError(row.mask_path)
            for branch, heat in zip(("ppl", "xpl"), maps):
                image = dataset.read(row[branch + "_path"])
                h, w = image.shape[:2]
                heat = cv2.resize(heat, (w, h))
                color = cv2.applyColorMap(
                    (255 * heat).astype(np.uint8), cv2.COLORMAP_JET
                )
                overlay = cv2.addWeighted(
                    cv2.cvtColor(image, cv2.COLOR_RGB2BGR), 0.55, color, 0.45, 0
                )
                filename = f"fold{k}_{i:04}_{branch}.png"
                if not cv2.imwrite(str(out / filename), overlay):
                    raise OSError(filename)
                iou = hit = np.nan
                if mask is not None:
                    if mask.shape != heat.shape:
                        raise ValueError(
                            f"Mask dimensions do not match the image for {row.pair_id}"
                        )
                    iou, hit = overlap(heat, mask > 0, cfg["cam_threshold"])
                records.append(
                    {
                        "pair_id": row.pair_id,
                        "fold": k,
                        "branch": branch,
                        "file": filename,
                        "iou": iou,
                        "hit": hit,
                    }
                )
    table = pd.DataFrame(records)
    table.to_csv(out / "overlap.csv", index=False)
    print(table.groupby("branch")[["iou", "hit"]].agg(["count", "mean"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    explain(parser.parse_args().run)
