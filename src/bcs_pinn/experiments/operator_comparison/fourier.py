"""A conditioned Fourier control that is complex-linear in the source."""

import numpy as np
import torch
from torch import Tensor, nn


class FourierOperator(nn.Module):
    """Mix low Fourier modes and pointwise channels on a padded grid."""

    def __init__(self, modes: int = 8) -> None:
        super().__init__()
        self.modes = modes
        self.condition = nn.Sequential(
            nn.Conv2d(12, 24, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(24, 12, 1),
        )
        self.kernel = nn.Parameter(torch.randn(2 * modes, 2 * modes, 4, 4, 2) * 0.02)

    def forward(self, features: Tensor, z: complex, source: Tensor) -> Tensor:
        """Return a linear residual correction from the impurity source field."""
        ny, nx = features.shape[-2:]
        context = torch.cat(
            (
                features,
                features.new_full((1, ny, nx), z.real),
                features.new_full((1, ny, nx), np.log10(z.imag)),
            )
        )
        gates = self.condition(context.unsqueeze(0))[0].permute(1, 2, 0)
        ingate, outgate, diagonal = gates.chunk(3, dim=-1)
        field = (1 + ingate[..., None].tanh()) * source
        pad_y, pad_x = ny // 8, nx // 8
        transform = torch.fft.fft2(field, s=(ny + pad_y, nx + pad_x), dim=(0, 1))
        modes = min(self.modes, ny // 2, nx // 2)
        ky = torch.cat((torch.arange(modes), torch.arange(-modes, 0)))
        kx = ky
        extent = 2 * self.modes
        index = torch.cat((torch.arange(modes), torch.arange(extent - modes, extent)))
        weights = torch.view_as_complex(self.kernel[index[:, None], index[None, :]])
        low = weights.to(source.dtype) @ transform[ky[:, None], kx[None, :]]
        spectrum = torch.zeros_like(transform)
        spectrum[ky[:, None], kx[None, :]] = low
        mixed = torch.fft.ifft2(spectrum, dim=(0, 1))[:ny, :nx]
        result: Tensor = (
            mixed * (1 + outgate[..., None].tanh()) + diagonal[..., None] * source
        )
        return result
