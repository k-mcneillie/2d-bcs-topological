"""Reproducible hard-open BdG configurations built by the local reference code."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import scipy.sparse as sp
import torch
from numpy.typing import NDArray
from scipy.ndimage import distance_transform_edt
from torch import Tensor

from bernd.hamiltonian import BdGParams, build_clean, build_impurity_terms
from bernd.impurities.geometry import line, ring
from bernd.impurities.impurity import Impurity
from bernd.impurities.texture import apply_texture, optimal_pitch
from bernd.lattice import Lattice

Family = Literal["helix", "fm", "ring", "disorder", "double"]
ComplexArray = NDArray[np.complex128]
RealArray = NDArray[np.float64]


@dataclass(frozen=True)
class Case:
    """One Hamiltonian and the spatial features derived from its inputs."""

    name: str
    family: Family
    lattice: Lattice
    params: BdGParams
    vm: float
    sites: NDArray[np.intp]
    clean_onsite: ComplexArray
    potential: ComplexArray
    matrix: sp.csr_matrix
    features: Tensor

    @property
    def shape(self) -> tuple[int, int]:
        """Return the row and column counts."""
        return self.lattice.ny, self.lattice.nx


def build_case(
    rng: np.random.Generator,
    name: str,
    family: Family,
    nx: int = 40,
    ny: int = 40,
    *,
    length: int | None = None,
    vm: float | None = None,
    mu: float | None = None,
    density: float = 0.16,
) -> Case:
    """Draw physical parameters and assemble a numerical and tensor reference."""
    lattice = Lattice(nx, ny, "open")
    params = BdGParams(mu=float(rng.uniform(-3.8, -3.25)) if mu is None else mu)
    strength = float(rng.uniform(0.3, 2.6)) if vm is None else vm
    potential_strength = float(rng.uniform(-0.10, 0.10))
    phase = float(rng.uniform(-np.pi, np.pi))
    if family == "disorder":
        indices = rng.choice(nx * ny, size=round(density * nx * ny), replace=False)
        impurities = [
            Impurity(
                int(site % nx),
                int(site // nx),
                float(rng.uniform(-np.pi, np.pi)),
                float(np.arcsin(rng.uniform(-1.0, 1.0))),
                potential_strength,
            )
            for site in indices
        ]
    else:
        if family == "ring":
            positions = ring(lattice, min(nx, ny) / 5)
        else:
            chain_length = length or int(rng.integers(nx // 3, 3 * nx // 4))
            positions = line(lattice, chain_length)
        if family == "double":
            offset = ny // 8
            positions = [(x, y + dy) for dy in (-offset, offset) for x, y in positions]
        impurities = apply_texture(
            positions,
            "fm" if family == "fm" else "helix",
            phi=phase,
            theta=float(rng.uniform(-0.15, 0.15)),
            vs=potential_strength,
            pitch=optimal_pitch(params.t, params.mu),
            closed=family == "ring",
        )

    sites = np.asarray(
        [lattice.index(imp.x, imp.y) for imp in impurities], dtype=np.intp
    )
    clean = build_clean(lattice, params)
    magnetic, scalar = build_impurity_terms(lattice, impurities)
    perturbation = (strength * magnetic + scalar).tocoo()
    potential = np.zeros((ny * nx, 4, 4), dtype=np.complex128)
    potential[perturbation.row // 4, perturbation.row % 4, perturbation.col % 4] = (
        perturbation.data
    )
    spin = np.zeros((3, ny * nx))
    spin[:, sites] = strength * np.asarray([imp.spin for imp in impurities]).T
    mask = np.zeros((ny, nx), dtype=bool)
    mask.ravel()[sites] = True
    y, x = np.meshgrid(np.linspace(-1, 1, ny), np.linspace(-1, 1, nx), indexing="ij")
    features = np.concatenate(
        (
            spin.reshape(3, ny, nx),
            np.stack(
                [
                    mask * potential_strength,
                    mask,
                    np.exp(-distance_transform_edt(~mask) / 4.0),
                    x,
                    y,
                    np.full((ny, nx), params.mu + 3.6),
                    np.full((ny, nx), abs(params.delta)),
                ]
            ),
        )
    )
    return Case(
        name,
        family,
        lattice,
        params,
        strength,
        sites,
        np.asarray(clean[:4, :4].toarray(), dtype=np.complex128),
        potential,
        sp.csr_matrix(clean + perturbation),
        torch.tensor(features, dtype=torch.float32),
    )
