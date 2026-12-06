"""Multiscale lattice network with direct, site-resolved outputs."""

import torch
from torch import Tensor, nn
from torch.nn import functional


class FieldNetwork(nn.Module):
    """Map configuration channels to physical fields on a rectangular lattice."""

    def __init__(self, channels: int, outputs: int, width: int = 24) -> None:
        super().__init__()
        self.local = nn.Sequential(
            nn.Conv2d(channels, width, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.SiLU(),
        )
        self.coarse = nn.Sequential(
            nn.Conv2d(width, 2 * width, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(2 * width, 2 * width, 3, padding=1),
            nn.SiLU(),
        )
        self.output = nn.Sequential(
            nn.Conv2d(3 * width, width, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(width, outputs, 1),
        )

    def forward(self, features: Tensor) -> Tensor:
        """Return one field per output channel, with the original grid shape."""
        local = self.local(features)
        coarse = self.coarse(functional.avg_pool2d(local, 3, ceil_mode=True))
        expanded = functional.interpolate(
            coarse, size=local.shape[-2:], mode="bilinear", align_corners=False
        )
        fields: Tensor = self.output(torch.cat((local, expanded), dim=1))
        return fields
