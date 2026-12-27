import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from src.data.dataset import transforms
from src.data.splits import assign_folds
from src.explain import cams, overlap
from src.models.factory import build


class PipelineTests(unittest.TestCase):
    def test_groups(self) -> None:
        ids = np.repeat(np.arange(60), 15)
        df = pd.DataFrame({"thin_section_id": ids, "label": ids // 30})
        df["fold"] = assign_folds(df, 5, 42)
        self.assertTrue(df.groupby("thin_section_id").fold.nunique().eq(1).all())
        sections = df.drop_duplicates("thin_section_id")
        self.assertTrue(pd.crosstab(sections.fold, sections.label).eq(6).all().all())

    def test_alignment(self) -> None:
        im = np.random.default_rng(4).integers(256, size=(240, 240, 3), dtype=np.uint8)
        out = transforms(224, True, 42)(image=im, xpl=im.copy())
        torch.testing.assert_close(out["image"], out["xpl"])

    def test_overlap(self) -> None:
        heat = np.eye(3)
        self.assertEqual(overlap(heat, heat > 0, 0.5), (1.0, 1.0))
        self.assertEqual(overlap(heat * 0, heat > 0, 0.5), (0.0, 0.0))

    def test_modes(self) -> None:
        p, x = torch.randn(2, 3, 224, 224)
        for path in Path("configs").glob("*_dual.yaml"):
            cfg = yaml.safe_load(path.read_text())
            for mode in ("ppl_only", "xpl_only", "early_fusion", "dual_stream"):
                with self.subTest(path=path, mode=mode):
                    cfg.update(mode=mode, pretrained=False, freeze_backbone=True)
                    model = build(cfg).eval()
                    with torch.no_grad():
                        self.assertEqual(model(p[None], x[None]).shape, (1,))
                    if mode == "dual_stream":
                        maps = cams(model, p, x, cfg["backbone"].startswith("swin"))
                        self.assertEqual([m.shape for m in maps], [(7, 7)] * 2)
                        self.assertTrue(np.isfinite(maps).all())


if __name__ == "__main__":
    unittest.main()
