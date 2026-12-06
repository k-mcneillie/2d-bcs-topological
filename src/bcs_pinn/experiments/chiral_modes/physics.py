"""Chiral blocks, clean impurity lifts and independent SVD references."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import scipy.sparse as sp
import torch
from numpy.typing import NDArray
from scipy.sparse.linalg import LinearOperator, splu, svds
from torch import Tensor

from bernd.hamiltonian import BdGParams, build_clean, build_impurity_terms
from bernd.impurities.geometry import line
from bernd.impurities.impurity import Impurity
from bernd.impurities.texture import optimal_pitch
from bernd.lattice import Lattice

type RealArray = NDArray[np.float64]


def chiral_block(matrix: sp.csr_matrix) -> sp.csr_matrix:
    """Return B in the plus/minus chiral basis."""
    sites = matrix.shape[0] // 4
    particles = (4 * np.arange(sites)[:, None] + np.arange(2)).ravel()
    holes = particles + 2
    if np.max(np.abs(matrix.data.imag), initial=0.0) > 1e-12:
        raise ValueError(
            "The chiral block needs a real BdG Hamiltonian in the xz frame"
        )
    h = matrix[particles][:, particles].real
    pairing = matrix[particles][:, holes].real
    return sp.csr_matrix(h - pairing)


@dataclass(frozen=True)
class Chain:
    """One fixed-gap, hard-open and strictly coplanar chain."""

    name: str
    group: str
    nx: int
    ny: int
    pitch: float
    pitch_ratio: float
    mu: float
    vm: float
    sites: NDArray[np.intp]
    gauge: RealArray
    block: sp.csr_matrix
    features: Tensor
    lifts: tuple[RealArray, RealArray]
    factors: Tensor
    folded: Tensor
    edge: Tensor
    setup_seconds: float

    @property
    def length(self) -> int:
        """Return the number of impurity sites."""
        return len(self.sites)


def build_chain(
    name: str,
    group: str,
    nx: int,
    ny: int,
    length: int,
    vm: float,
    mu: float,
    pitch_ratio: float,
) -> Chain:
    """Assemble the label-free Chiral representation and cached folded matrices."""
    lattice = Lattice(nx, ny, "open")
    params = BdGParams(mu=mu)
    pitch = pitch_ratio * optimal_pitch(params.t, mu)
    impurities = [
        Impurity(x, y, phi=0.0, theta=pitch * j)
        for j, (x, y) in enumerate(line(lattice, length))
    ]
    sites = np.asarray(
        [lattice.index(imp.x, imp.y) for imp in impurities], dtype=np.intp
    )
    orbitals = (2 * sites[:, None] + np.arange(2)).ravel()
    xy = np.indices((ny, nx))
    gauge = np.repeat((-1.0) ** (xy[0] + xy[1]).ravel(), 2)
    stagger = sp.diags(gauge)
    b0 = (stagger @ chiral_block(build_clean(lattice, params)) @ stagger).tocsc()
    magnetic, _ = build_impurity_terms(lattice, impurities)
    block = (b0 + vm * (stagger @ chiral_block(magnetic) @ stagger)).tocsr()
    start = perf_counter()
    injection = np.zeros((2 * lattice.n_sites, len(orbitals)))
    injection[orbitals, np.arange(len(orbitals))] = 1.0
    factor = splu(b0)
    right = factor.solve(injection)
    left = factor.solve(injection, trans="T")
    q_left, r_left = np.linalg.qr(left, mode="reduced")
    q_right, r_right = np.linalg.qr(right, mode="reduced")
    btu, bv = block.T @ q_left, block @ q_right
    folded = np.stack((btu.T @ btu, bv.T @ bv))
    susceptibility = right[orbitals].reshape(length, 2, length, 2)
    edge = np.linalg.norm(susceptibility, axis=(1, 3))
    j = np.arange(length)
    features = np.column_stack(
        (
            vm * np.cos(pitch * j),
            vm * np.sin(pitch * j),
            2 * j / (length - 1) - 1,
            np.exp(-j / 6),
            np.exp(-(length - 1 - j) / 6),
            np.full(length, vm),
            np.full(length, mu + 3.6),
            np.full(length, pitch / np.pi),
        )
    )
    return Chain(
        name,
        group,
        nx,
        ny,
        pitch,
        pitch_ratio,
        mu,
        vm,
        sites,
        gauge,
        block,
        torch.tensor(features, dtype=torch.float32),
        (q_left, q_right),
        torch.from_numpy(np.stack((r_left, r_right))),
        torch.from_numpy(folded),
        torch.tensor(edge, dtype=torch.float32),
        perf_counter() - start,
    )


def reference_svd(block: sp.csr_matrix) -> tuple[RealArray, RealArray, RealArray]:
    """Compute the two smallest singular triplets through the inverse block.

    This uses sparse LU and a largest-singular-value solve on B inverse. The
    singular vectors exchange sides and the singular values are reciprocated.
    """
    factor = splu(block.tocsc())
    inverse = LinearOperator(
        block.shape,
        matvec=factor.solve,
        matmat=factor.solve,
        rmatvec=lambda rhs: factor.solve(rhs, trans="T"),
        rmatmat=lambda rhs: factor.solve(rhs, trans="T"),
        dtype=np.float64,
    )
    initial = np.random.default_rng(509).normal(size=block.shape[0])
    right, s_inv, left_t = svds(inverse, k=2, which="LM", v0=initial, tol=1e-11)
    order = np.argsort(-s_inv)
    return (
        np.asarray(1.0 / s_inv[order]),
        np.asarray(left_t.T[:, order]),
        np.asarray(right[:, order]),
    )


def folded_ritz(chain: Chain, coefficients: Tensor) -> tuple[Tensor, Tensor]:
    """Find each chiral minimum inside the encoder's lifted trial space."""
    trial, _ = torch.linalg.qr(chain.factors @ coefficients.double(), mode="reduced")
    projected = trial.mT @ chain.folded @ trial
    energies, vectors = torch.linalg.eigh((projected + projected.mT) / 2)
    modes: Tensor = (trial @ vectors[..., :1]).squeeze(-1)
    return energies[:, 0], modes
