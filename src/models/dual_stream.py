import torch
from torch import Tensor, nn


def head(width: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(width, 128), nn.GELU(), nn.Dropout(dropout), nn.Linear(128, 1)
    )


class DualStream(nn.Module):
    def __init__(self, ppl: nn.Module, xpl: nn.Module, dropout: float) -> None:
        super().__init__()
        self.ppl, self.xpl = ppl, xpl
        self.head = head(ppl.num_features + xpl.num_features, dropout)

    def forward(self, ppl: Tensor, xpl: Tensor) -> Tensor:
        features = torch.cat([self.ppl(ppl), self.xpl(xpl)], dim=1)
        return self.head(features).squeeze(1)
