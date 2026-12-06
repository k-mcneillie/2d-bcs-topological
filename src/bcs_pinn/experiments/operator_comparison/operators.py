"""Learned and numerical trial spaces for the same retarded Green problem."""

from time import perf_counter
from typing import Literal, NamedTuple

import numpy as np
import torch
from torch import Tensor, nn

from bcs_pinn.experiments.bdg import (
    apply_clean_torch,
    apply_hamiltonian,
    clean_inverse,
    majorana_transform,
)
from bcs_pinn.experiments.cases import Case, ComplexArray
from bcs_pinn.experiments.operator_comparison.fourier import FourierOperator
from bcs_pinn.experiments.operator_comparison.graph import (
    ImpurityEncoder,
    ImpurityGraph,
    impurity_graph,
)
from bcs_pinn.experiments.subspace import SubspaceNetwork, trial_basis

ModelName = Literal["grid", "gnn", "transformer", "ngo", "fno"]
MODELS: tuple[ModelName, ...] = ("grid", "gnn", "transformer", "ngo", "fno")
REFERENCE_SHIFT = 0.04j


class Problem(NamedTuple):
    """Hamiltonian data shared by candidate architectures."""

    case: Case
    sites: Tensor
    onsite: Tensor
    potential: Tensor
    lift: Tensor
    graph: ImpurityGraph
    lift_seconds: float
    graph_seconds: float


def prepare_problem(case: Case) -> Problem:
    """Build the clean lift and the sparse graph once per configuration."""
    start = perf_counter()
    inverse = clean_inverse(case, REFERENCE_SHIFT)
    lift_seconds = perf_counter() - start
    start = perf_counter()
    graph = impurity_graph(case, inverse)
    graph_seconds = perf_counter() - start
    potential = torch.from_numpy(case.potential).reshape(*case.shape, 4, 4)
    return Problem(
        case,
        torch.from_numpy(case.sites),
        potential + torch.from_numpy(case.clean_onsite),
        potential,
        torch.from_numpy(inverse),
        graph,
        lift_seconds,
        graph_seconds,
    )


class Query(NamedTuple):
    """A shifted system with one or more sources and their known clean response."""

    z: complex
    rhs: Tensor
    inverse: Tensor
    clean: Tensor
    scattering: Tensor


def make_query(
    problem: Problem, z: complex, rhs: ComplexArray, inverse: Tensor | None = None
) -> Query:
    """Construct the exact clean response and the first impurity source term."""
    b = torch.from_numpy(rhs.reshape(*problem.case.shape, 4, -1))
    if inverse is None:
        inverse = torch.from_numpy(clean_inverse(problem.case, z))
    clean = apply_clean_torch(b, inverse)
    return Query(z, b, inverse, clean, problem.potential @ clean)


class Basis(NamedTuple):
    """An encoded basis and its reduced Hamiltonian or configuration features."""

    vectors: Tensor
    reduced: Tensor
    applied: Tensor | None = None
    gram: Tensor | None = None


def project_hamiltonian(
    problem: Problem, vectors: Tensor, *, minimum_residual: bool = False
) -> Basis:
    """Assemble the exact Galerkin Hamiltonian on orthonormal trial columns."""
    rank = vectors.shape[-1]
    applied = apply_hamiltonian(vectors, problem.onsite, problem.case.params.t)
    applied = applied.reshape(-1, rank)
    reduced = vectors.reshape(-1, rank).mH @ applied
    reduced = (reduced + reduced.mH) / 2
    if minimum_residual:
        return Basis(vectors, reduced, applied, applied.mH @ applied)
    return Basis(vectors, reduced)


def coarse_action(basis: Basis, query: Query) -> Tensor:
    """Correct the clean solution with a small shifted Galerkin solve."""
    rank = basis.reduced.shape[0]
    left = basis.vectors.reshape(-1, rank)
    residual = query.scattering.reshape(left.shape[0], -1)
    identity = torch.eye(rank, dtype=left.dtype)
    projected = left.mH @ residual
    if basis.applied is None or basis.gram is None:
        matrix = query.z * identity - basis.reduced
    else:
        # Normal equations for the least-residual correction in span(U).
        matrix = (abs(query.z) ** 2 + 1e-12) * identity
        matrix = matrix - 2 * query.z.real * basis.reduced + basis.gram
        projected = query.z.conjugate() * projected - basis.applied.mH @ residual
    coefficients = torch.linalg.solve(matrix, projected)
    value: Tensor = query.clean + (left @ coefficients).reshape_as(query.clean)
    return value


class LearnedOperator(nn.Module):
    """Choose an encoder and decode a Green action linear in the source."""

    def __init__(self, name: ModelName, rank: int, *, tuned: bool = False) -> None:
        super().__init__()
        self.name = name
        self.rank = rank
        self.tuned = tuned
        self.grid = SubspaceNetwork(rank) if name == "grid" else None
        self.graph_encoder = (
            ImpurityEncoder(rank, attention=name == "transformer")
            if name in ("gnn", "transformer", "ngo")
            else None
        )
        self.fourier = FourierOperator() if name == "fno" else None
        self.decoder: nn.Sequential | None = None
        if name == "ngo":
            if tuned:
                output = nn.Linear(32, 2 * rank**2)
                assert output.bias is not None
                nn.init.zeros_(output.weight)
                nn.init.zeros_(output.bias)
                self.decoder = nn.Sequential(nn.Linear(34, 32), nn.SiLU(), output)
            else:
                self.decoder = nn.Sequential(
                    nn.Linear(34, 32), nn.SiLU(), nn.Linear(32, 2 * rank**2)
                )

    def encode(self, problem: Problem) -> Basis | None:
        """Encode the configuration once, independently of sources and queries."""
        if self.decoder is not None and not np.any(
            problem.case.potential[problem.case.sites]
        ):
            return None
        if self.grid is not None:
            raw = self.grid.trial_columns(problem.case.features)
        elif self.graph_encoder is not None:
            sources, embedding = self.graph_encoder(problem.graph)
            if self.name == "ngo":
                q, _ = torch.linalg.qr(sources.double().reshape(-1, self.rank))
                nambu: Tensor = torch.matmul(
                    majorana_transform(),
                    q.to(torch.complex128).reshape(-1, 4, self.rank),
                )
                return Basis(nambu.reshape(-1, self.rank), embedding)
            raw = sources.new_zeros((problem.case.lattice.n_sites, 4, self.rank))
            raw[problem.sites] = sources
            raw = raw.reshape(*problem.case.shape, 4, self.rank).double()
        else:
            return None
        lifted = trial_basis(raw, problem.case.features[4], problem.lift)
        return project_hamiltonian(problem, lifted, minimum_residual=self.tuned)

    def forward(self, problem: Problem, query: Query, basis: Basis | None) -> Tensor:
        """Evaluate the selected linear action at a shifted query."""
        if self.fourier is not None:
            correction: Tensor = self.fourier(
                problem.case.features, query.z, query.scattering
            )
            if self.tuned:
                support = problem.case.features[4, :, :, None, None]
                correction = query.scattering + support * correction
                correction = apply_clean_torch(correction, query.inverse)
            return query.clean + correction
        if basis is None:
            if self.decoder is not None:
                return query.clean
            raise ValueError("A projected operator needs an encoded basis")
        if self.decoder is None:
            return coarse_action(basis, query)
        condition = basis.reduced.new_tensor([query.z.real, np.log10(query.z.imag)])
        decoder = self.decoder(torch.cat((basis.reduced, condition)))
        coefficients = torch.view_as_complex(
            decoder.reshape(self.rank, self.rank, 2).contiguous()
        ).to(torch.complex128)
        incoming = query.scattering if self.tuned else query.clean
        field = incoming.reshape(-1, 4, query.clean.shape[-1])
        local = field[problem.sites].reshape(4 * len(problem.sites), -1)
        scattered = basis.vectors @ (coefficients @ (basis.vectors.mH @ local))
        if self.tuned:
            scattered = local + scattered
        injected = torch.zeros_like(field)
        injected[problem.sites] = scattered.reshape(len(problem.sites), 4, -1)
        return query.clean + apply_clean_torch(
            injected.reshape_as(query.clean), query.inverse
        )


def residual_loss(model: LearnedOperator, problem: Problem, query: Query) -> Tensor:
    """Measure full shifted-system residuals without solution labels."""
    value = model(problem, query, model.encode(problem))
    residual = (
        query.rhs
        - query.z * value
        + apply_hamiltonian(value, problem.onsite, problem.case.params.t)
    )
    normalised = residual.abs().square().sum((0, 1, 2)) / query.rhs.abs().square().sum(
        (0, 1, 2)
    )
    if model.tuned:
        scale = query.scattering.abs().square().sum((0, 1, 2)) + 1e-8
        if model.name in ("ngo", "fno"):
            # These decoders produce an impurity source with an exact clean lift.
            return torch.log1p(residual.abs().square().sum((0, 1, 2)) / scale).mean()
        charge = problem.potential @ value
        reconstructed = query.clean + apply_clean_torch(charge, query.inverse)
        warm_residual = charge - problem.potential @ reconstructed
        warm_loss = torch.log1p(warm_residual.abs().square().sum((0, 1, 2)) / scale)
        return (warm_loss + 0.25 * torch.log1p(normalised)).mean()
    return torch.log1p(normalised).mean()
