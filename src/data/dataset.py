from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset


def metadata(root: Path) -> pd.DataFrame:
    df = pd.read_csv(root / "metadata.csv", dtype=str, keep_default_na=False)
    required = ["pair_id", "thin_section_id", "label", "ppl_path", "xpl_path"]
    for col in required:
        df[col] = df[col].str.strip()
        if (df[col] == "").any():
            raise ValueError(f"Missing value in {col}")
    if not df.pair_id.is_unique or set(df.label) != {"0", "1"}:
        raise ValueError(
            "Each pair_id must be unique and labels must include both 0 and 1 only."
        )
    df["label"] = df.label.astype(int)
    df["mask_path"] = df.get("mask_path", "")
    seen = set()
    for col in ["ppl_path", "xpl_path", "mask_path"]:
        for value in df[col].str.strip():
            if not value:
                continue
            path = (root / value).resolve()
            if not path.is_file():
                raise FileNotFoundError(path)
            if col != "mask_path":
                if path in seen:
                    raise ValueError(f"Duplicate image path: {path}")
                seen.add(path)
    df["mask_path"] = df.mask_path.str.strip()
    return df


def transforms(size: int, train: bool, seed: int) -> A.Compose:
    steps = [A.Resize(size, size)]
    if train:
        steps = [
            A.Rotate(limit=(0, 360), border_mode=cv2.BORDER_REFLECT_101, p=1),
            A.HorizontalFlip(),
            A.VerticalFlip(),
            A.RandomResizedCrop(
                size=(size, size), scale=(0.75, 1.0), ratio=(0.95, 1.05), p=1
            ),
            A.RandomBrightnessContrast(0.05, 0.05, p=0.3),
        ]
    return A.Compose(
        [*steps, A.Normalize(), ToTensorV2()],
        additional_targets={"xpl": "image"},
        seed=seed,
    )


class Pairs(Dataset):
    def __init__(
        self,
        root: Path,
        frame: pd.DataFrame,
        size: int,
        train: bool = False,
        seed: int = 42,
    ) -> None:
        self.root = root
        self.frame = frame.reset_index(drop=True)
        self.transform = transforms(size, train, seed)

    def read(self, path: str) -> np.ndarray:
        image = cv2.imread(str(self.root / path))
        if image is None:
            raise ValueError(path)
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, float]:
        row = self.frame.iloc[index]
        # For patch extraction, apply the same crop coordinates to both images here.
        result = self.transform(
            image=self.read(row.ppl_path), xpl=self.read(row.xpl_path)
        )
        return result["image"], result["xpl"], float(row.label)
