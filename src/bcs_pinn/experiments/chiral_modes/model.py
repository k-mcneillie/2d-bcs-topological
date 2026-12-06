"""Four encoders for the real impurity sources of the chiral modes."""

from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional

from bcs_pinn.experiments.chiral_modes.physics import Chain

ModelName = Literal["gnn", "fno", "transformer", "endpoint"]
MODELS: tuple[ModelName, ...] = ("gnn", "fno", "transformer", "endpoint")


class ChiralSources(nn.Module):
    """Predict trial sources using graph, Fourier, attention or endpoint features."""

    def __init__(self, name: ModelName, rank: int) -> None:
        super().__init__()
        self.name = name
        self.rank = rank
        width = 24
        self.width = width
        self.embed = nn.Linear(8, width)
        self.head = nn.Sequential(
            nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 4 * rank)
        )
        if name == "gnn":
            self.message = nn.Linear(2 * width, width)
        elif name == "fno":
            self.kernel = nn.Parameter(torch.randn(9, width, width, 2) * 0.04)
            self.skip = nn.Linear(width, width)
        elif name == "transformer":
            self.attention = nn.MultiheadAttention(width, 4, batch_first=True)
            self.edge_weight = nn.Parameter(torch.tensor(1.0))
        else:
            self.ends = nn.Sequential(nn.Linear(2 * width, width), nn.SiLU())
            self.decay = nn.Linear(width, 2 * rank)
            head = self.head[-1]
            assert isinstance(head, nn.Linear) and head.bias is not None
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, chain: Chain) -> Tensor:
        """Return coefficients with shape (sector, impurity spin orbital, rank)."""
        nodes = functional.silu(self.embed(chain.features))
        if self.name == "gnn":
            distance = torch.arange(chain.length)
            neighbours = (distance[:, None] - distance[None, :]).abs() <= 3
            weights = chain.edge * neighbours
            weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-8)
            for _ in range(3):
                nodes = nodes + functional.silu(
                    self.message(torch.cat((nodes, weights @ nodes), dim=-1))
                )
        elif self.name == "fno":
            padded = chain.length + chain.length // 4
            for _ in range(2):
                spectrum = torch.fft.rfft(nodes, n=padded, dim=0)
                modes = min(len(spectrum), len(self.kernel))
                transformed = torch.zeros_like(spectrum)
                kernel = torch.view_as_complex(self.kernel[:modes].contiguous())
                transformed[:modes] = (kernel @ spectrum[:modes, :, None]).squeeze(-1)
                field = torch.fft.irfft(transformed, n=padded, dim=0)[: chain.length]
                nodes = nodes + functional.silu(self.skip(nodes) + field)
        elif self.name == "transformer":
            bias = self.edge_weight * torch.log1p(10 * chain.edge)
            for _ in range(2):
                values = nodes.unsqueeze(0)
                updated, _ = self.attention(
                    values, values, values, attn_mask=bias, need_weights=False
                )
                nodes = nodes + updated[0]
        elif self.name == "endpoint":
            ends = self.ends(torch.cat((nodes[0], nodes[-1])))
            nodes = nodes + ends
        output = self.head(nodes).reshape(chain.length, 2, 2, self.rank)
        if self.name == "endpoint":
            decay = 2 + 20 * self.decay(ends).reshape(2, self.rank).sigmoid()
            x = torch.arange(chain.length, dtype=nodes.dtype)
            envelope = torch.exp(-x[:, None, None] / decay)
            envelope = envelope + envelope.flip((0,))
            output = output * envelope[:, :, None, :]
        coefficients: Tensor = output.permute(1, 0, 2, 3).reshape(
            2, 2 * chain.length, self.rank
        )
        if self.name == "endpoint":
            coefficients = coefficients + endpoint_sources(chain.length, self.rank)
        return coefficients


def endpoint_sources(length: int, rank: int) -> Tensor:
    """Return point sources at the two ends, shared by both chiral sectors."""
    width = 2 * length
    left = rank // 2
    orbitals = torch.cat(
        (torch.arange(left), torch.arange(width - (rank - left), width))
    )
    sources = functional.one_hot(orbitals, num_classes=width).T.float()
    return sources.unsqueeze(0).expand(2, -1, -1)
