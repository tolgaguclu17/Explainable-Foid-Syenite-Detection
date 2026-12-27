"""Generate paired synthetic images with matching geometry."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def generate(root: Path, sections: int, pairs: int, seed: int) -> None:
    if sections < 10 or sections % 2 or pairs < 1:
        raise ValueError(
            "Provide an even number of sections (at least 10) and at least one FOV per section."
        )
    if (root / "metadata.csv").exists() or (root / "raw").exists():
        raise FileExistsError(
            "Choose an empty directory to avoid overwriting existing data."
        )
    rng = np.random.default_rng(seed)
    for folder in ("ppl", "xpl", "masks"):
        (root / "raw" / folder).mkdir(parents=True)
    rows = []
    for i in range(sections):
        section = f"SYN{i + 1:02}"
        label = i % 2
        for j in range(1, pairs + 1):
            pair = f"{section}_FOV{j:02}"
            texture = cv2.resize(
                rng.integers(30, 200, (16, 16), dtype=np.uint8),
                (256, 256),
                interpolation=cv2.INTER_CUBIC,
            )
            ppl = cv2.cvtColor(texture, cv2.COLOR_GRAY2BGR)
            xpl = cv2.applyColorMap(texture, cv2.COLORMAP_TURBO)
            mask = np.zeros_like(texture)
            images = {"ppl": ppl, "xpl": xpl}
            if label:
                cv2.circle(mask, tuple(rng.integers(60, 196, 2)), 46, 255, -1)
                ppl[mask > 0] = (220, 235, 240)
                xpl[mask > 0] = (45, 20, 30)
                images["masks"] = mask
            paths = {}
            for key, image in images.items():
                path = f"raw/{key}/{pair}.png"
                if not cv2.imwrite(str(root / path), image):
                    raise OSError(path)
                paths[key] = path
            rows.append(
                {
                    "pair_id": pair,
                    "thin_section_id": section,
                    "label": label,
                    "ppl_path": paths["ppl"],
                    "xpl_path": paths["xpl"],
                    "mask_path": paths.get("masks", ""),
                    "fov_index": j,
                    "magnification": "10x",
                    "notes": "synthetic",
                }
            )
    pd.DataFrame(rows).to_csv(root / "metadata.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--sections", type=int, default=10)
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    generate(**vars(parser.parse_args()))
