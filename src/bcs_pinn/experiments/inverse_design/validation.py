"""Independent full-lattice checks for coplanar helical candidates."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from bcs_pinn.experiments.chiral_modes.physics import chiral_block, reference_svd
from bcs_pinn.experiments.inverse_design.substrate import (
    OpenSubstrate,
    Positions,
    RealArray,
)
from bernd.hamiltonian import build_hamiltonian
from bernd.impurities.impurity import Impurity
from bernd.spectrum.greens import greens_block


@dataclass(frozen=True)
class EndModes:
    """Full-lattice energy and localization diagnostics for the lowest pair."""

    splitting: float
    gap: float
    end_weight: float
    off_impurity_weight: float


def reference_matrix(
    substrate: OpenSubstrate,
    positions: Positions,
    parameters: RealArray,
    *,
    spin_defect: float = 0.0,
) -> sp.csr_matrix:
    """Assemble a real BdG helix with the local independent Hamiltonian builder."""
    strength, pitch = parameters
    impurities = [Impurity(x, y, theta=i * pitch) for i, (x, y) in enumerate(positions)]
    if spin_defect:
        index = len(positions) // 3
        imp = impurities[index]
        impurities[index] = Impurity(imp.x, imp.y, theta=imp.theta + spin_defect)
    return build_hamiltonian(
        substrate.lattice, substrate.params, impurities, float(strength)
    )


def reference_ldos(
    substrate: OpenSubstrate,
    matrix: sp.csr_matrix,
    probes: Positions,
    shifts: Sequence[complex],
) -> RealArray:
    """Verify electron LDOS with full-lattice sparse LU at matched shifts."""
    sites = [substrate.lattice.index(*point) for point in probes]
    eta = shifts[0].imag
    if any(z.imag != eta for z in shifts):
        raise ValueError("full-lattice reference requires a common broadening")
    blocks = greens_block(matrix, sites, [z.real for z in shifts], eta)
    diagonal = blocks.diagonal(axis1=-2, axis2=-1).reshape(len(shifts), len(sites), 4)
    return np.asarray(-diagonal[..., :2].imag.sum(axis=-1).T / np.pi)


def end_modes(
    substrate: OpenSubstrate,
    matrix: sp.csr_matrix,
    positions: Positions,
    *,
    radius: float = 8.0,
) -> EndModes:
    """Check that opposite chiral components localize at distinct endpoints."""
    ends = np.asarray([positions[0], positions[-1]])
    if np.linalg.norm(ends[0] - ends[1]) <= 2 * radius:
        raise ValueError("endpoint regions must be disjoint")
    energies, left, right = reference_svd(chiral_block(matrix))
    lattice = substrate.lattice
    y, x = np.indices((lattice.ny, lattice.nx))
    coordinates = np.column_stack((x.ravel(), y.ravel()))
    distances = np.linalg.norm(coordinates[:, None, :] - ends, axis=-1)
    densities = np.stack(
        [np.square(mode[:, 0]).reshape(-1, 2).sum(axis=1) for mode in (left, right)]
    )
    weight = densities @ (distances <= radius)
    end_weight = max(min(weight[0, 0], weight[1, 1]), min(weight[0, 1], weight[1, 0]))
    impurity_sites = [lattice.index(*point) for point in positions]
    return EndModes(
        splitting=float(energies[0]),
        gap=float(energies[1]),
        end_weight=float(end_weight),
        off_impurity_weight=float(1 - densities[:, impurity_sites].sum(axis=1).mean()),
    )
