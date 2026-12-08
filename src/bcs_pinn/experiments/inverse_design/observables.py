"""Subgap poles and fixed-pairing energy differences from impurity determinants."""

import numpy as np
from scipy.linalg import eigvalsh
from scipy.optimize import brentq

from bcs_pinn.experiments.inverse_design.scattering import (
    magnetic_blocks,
    scattering_matrix,
)
from bcs_pinn.experiments.inverse_design.substrate import (
    ComplexArray,
    OpenSubstrate,
    Positions,
    RealArray,
)


def subgap_energies(
    substrate: OpenSubstrate,
    impurities: Positions,
    moments: RealArray,
    *,
    count: int = 2,
    ceiling: float | None = None,
) -> RealArray:
    """Find up to count nonnegative BdG poles below the clean pairing gap.

    Zero energies are counted once per particle-hole pair. The ceiling is
    exclusive, and the result can be shorter when there are fewer subgap pairs.
    """
    sites = substrate.indices(impurities)
    if moments.shape != (len(impurities), 3) or not np.isfinite(moments).all():
        raise ValueError("provide one finite exchange vector per impurity")
    end = substrate.gap * (1 - 1e-7) if ceiling is None else ceiling
    if count < 1 or not 0 < end < substrate.gap:
        raise ValueError("count must be positive and ceiling inside the pairing gap")
    amplitude = np.linalg.norm(moments, axis=1)
    active = amplitude > 0
    if not np.any(active):
        return np.empty(0, dtype=np.float64)
    sites = sites[:, active]
    # Each nonzero magnetic block squares to |Vm*S|^2 I.
    blocks = magnetic_blocks(moments[active] / amplitude[active, None] ** 2)

    def secular(energy: float) -> ComplexArray:
        clean = substrate.project(energy, substrate.kernel(energy), sites, sites)
        matrix = -((clean + clean.conj().T) / 2)
        for i, block in enumerate(blocks):
            orbitals = slice(4 * i, 4 * i + 4)
            matrix[orbitals, orbitals] += block
        return matrix

    # V^-1 - G0(E) is Hermitian and strictly increasing in the clean gap.
    begin_values = eigvalsh(secular(0), check_finite=False)
    end_values = eigvalsh(secular(end), check_finite=False)
    zero_tolerance = 1e-12
    roots = [0.0] * (np.count_nonzero(abs(begin_values) <= zero_tolerance) // 2)
    first = int(np.searchsorted(end_values, 0, side="right"))
    last = int(np.searchsorted(begin_values, -zero_tolerance))
    crossings = range(last - 1, first - 1, -1)
    for index in crossings[: max(0, count - len(roots))]:

        def branch(energy: float, index: int = index) -> float:
            value = eigvalsh(
                secular(energy), subset_by_index=[index, index], check_finite=False
            )
            return float(value[0])

        roots.append(brentq(branch, 0, end, xtol=1e-12))
    return np.asarray(roots[:count], dtype=np.float64)


def ground_state_shift(
    substrate: OpenSubstrate,
    impurities: Positions,
    moments: RealArray,
    *,
    nodes: int = 96,
) -> float:
    """Integrate the zero-temperature magnetic contribution relative to clean.

    Magnetic exchange is traceless in the normal block, and the fixed pairing
    contribution cancels. The BdG energy shift is -1/2 times the change in the
    sum of positive energies. Integrating log|det(I - G0(iw)V)| over positive
    imaginary frequencies gives pi times that sum difference.
    """
    sites = substrate.indices(impurities)
    if moments.shape != (len(impurities), 3) or not np.isfinite(moments).all():
        raise ValueError("provide one finite exchange vector per impurity")
    if nodes < 2:
        raise ValueError("use at least two quadrature nodes")
    potential = magnetic_blocks(moments)
    points, weights = np.polynomial.legendre.leggauss(nodes)
    angles = np.pi / 4 * (points + 1)
    scale = max(abs(substrate.params.t), substrate.gap) or 1.0
    integral = 0.0
    for angle, weight in zip(angles, weights, strict=True):
        z = complex(0, scale * np.tan(angle))
        clean = substrate.project(z, substrate.kernel(z), sites, sites)
        _, logabs = np.linalg.slogdet(scattering_matrix(clean, potential))
        integral += weight * logabs * scale / np.cos(angle) ** 2
    return float(-integral / 8)
