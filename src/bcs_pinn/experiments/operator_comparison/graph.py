"""Impurity message passing and latent attention with exact substrate edges."""

from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor, nn

from bcs_pinn.experiments.bdg import apply_clean
from bcs_pinn.experiments.cases import Case, ComplexArray


class ImpurityGraph(NamedTuple):
    """Sparse graph of selected impurities and boundary-matched clean blocks."""

    features: Tensor
    neighbours: Tensor
    edges: Tensor


def impurity_graph(case: Case, inverse: ComplexArray) -> ImpurityGraph:
    """Gather exact clean 4×4 blocks on the nearest-impurity edges."""
    ny, nx = case.shape
    sites = case.sites
    positions = np.column_stack((sites // nx, sites % nx))
    offsets = positions[None, :, :] - positions[:, None, :]
    distance = np.linalg.norm(offsets, axis=-1)
    neighbours = np.lexsort((np.broadcast_to(sites, distance.shape), distance))[
        :, : min(len(sites), 12)
    ]
    blocks = np.empty((*neighbours.shape, 4, 4), dtype=np.complex128)
    for start in range(0, len(sites), 12):
        selected = sites[start : start + 12]
        orbitals = (4 * selected[:, None] + np.arange(4)).ravel()
        rhs = np.zeros((ny * nx * 4, len(orbitals)), dtype=np.complex128)
        rhs[orbitals, np.arange(len(orbitals))] = 1
        columns = apply_clean(rhs.reshape(ny, nx, 4, -1), inverse)
        columns = columns.reshape(ny * nx, 4, len(selected), 4)
        row = np.arange(start, start + len(selected))
        blocks[row] = columns[sites[neighbours[row]], :, np.arange(len(row))[:, None]]
    row = np.arange(len(sites))[:, None]
    displacement = offsets[row, neighbours] / 4.0
    edges = np.concatenate(
        (
            displacement,
            blocks.real.reshape(*neighbours.shape, 16),
            blocks.imag.reshape(*neighbours.shape, 16),
        ),
        axis=-1,
    )
    sites_tensor = torch.from_numpy(sites)
    return ImpurityGraph(
        case.features.flatten(1).T[sites_tensor],
        torch.from_numpy(neighbours.astype(np.intp)),
        torch.tensor(edges, dtype=torch.float32),
    )


class ImpurityEncoder(nn.Module):
    """Encode impurity trial fields with local messages or sparse global attention."""

    def __init__(self, rank: int, *, attention: bool = False) -> None:
        super().__init__()
        width = 32
        self.width = width
        self.rank = rank
        self.node = nn.Linear(10, width)
        self.edge = nn.Sequential(nn.Linear(34, width), nn.SiLU(), nn.Linear(width, 1))
        self.message = nn.Linear(width, width)
        self.update = nn.Sequential(nn.Linear(2 * width, width), nn.SiLU())
        self.output = nn.Linear(width, 4 * rank)
        if attention:
            self.keys: nn.Linear | None = nn.Linear(width, width)
            self.queries: nn.Linear | None = nn.Linear(width, width)
            self.tokens: nn.Parameter | None = nn.Parameter(
                torch.randn(1, 8, width) / width**0.5
            )
            self.read: nn.MultiheadAttention | None = nn.MultiheadAttention(
                width, 4, batch_first=True
            )
            self.write: nn.MultiheadAttention | None = nn.MultiheadAttention(
                width, 4, batch_first=True
            )
        else:
            self.keys = self.queries = self.tokens = self.read = self.write = None

    def forward(self, graph: ImpurityGraph) -> tuple[Tensor, Tensor]:
        """Return real Majorana source columns and a pooled configuration vector."""
        nodes = self.node(graph.features)
        edge_logits = self.edge(graph.edges).squeeze(-1)
        for _ in range(2):
            logits = edge_logits
            if self.keys is not None and self.queries is not None:
                logits = (
                    logits
                    + (
                        self.queries(nodes)[:, None]
                        * self.keys(nodes)[graph.neighbours]
                    ).sum(dim=-1)
                    / self.width**0.5
                )
            messages = self.message(nodes)[graph.neighbours]
            pooled = (messages * logits.softmax(dim=1)[..., None]).sum(dim=1)
            nodes = nodes + self.update(torch.cat((nodes, pooled), dim=-1))
        if self.tokens is not None and self.read is not None and self.write is not None:
            state = nodes.unsqueeze(0)
            tokens, _ = self.read(self.tokens, state, state, need_weights=False)
            updated, _ = self.write(state, tokens, tokens, need_weights=False)
            nodes = nodes + updated[0]
        return self.output(nodes).reshape(-1, 4, self.rank), nodes.mean(dim=0)
