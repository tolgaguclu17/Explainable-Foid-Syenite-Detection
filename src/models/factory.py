import timm
import torch
from torch import Tensor, nn

from .dual_stream import DualStream, head


class SingleStream(nn.Module):
    def __init__(self, encoder: nn.Module, mode: str, dropout: float) -> None:
        super().__init__()
        self.encoder, self.mode = encoder, mode
        self.head = head(encoder.num_features, dropout)

    def forward(self, ppl: Tensor, xpl: Tensor) -> Tensor:
        if self.mode == "early_fusion":
            image = torch.cat([ppl, xpl], dim=1)
        else:
            image = ppl if self.mode == "ppl_only" else xpl
        return self.head(self.encoder(image)).squeeze(1)


def build(cfg: dict, restore: bool = False) -> nn.Module:
    name, mode = cfg["backbone"], cfg["mode"]
    if mode not in ("ppl_only", "xpl_only", "early_fusion", "dual_stream"):
        raise ValueError(mode)
    if name not in ("convnext_tiny", "swin_tiny_patch4_window7_224"):
        raise ValueError(name)

    def encoder() -> nn.Module:
        options = {"img_size": cfg["img_size"]} if name.startswith("swin") else {}
        # timm adapts the pretrained input weights to the requested channel count.
        net = timm.create_model(
            name,
            pretrained=cfg["pretrained"] and not restore,
            num_classes=0,
            in_chans=6 if mode == "early_fusion" else 3,
            **options,
        )
        return net.requires_grad_(not cfg["freeze_backbone"])

    if mode == "dual_stream":
        return DualStream(encoder(), encoder(), cfg["dropout"])
    return SingleStream(encoder(), mode, cfg["dropout"])
