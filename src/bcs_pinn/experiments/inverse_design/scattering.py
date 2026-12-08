"""Exact electron LDOS, spin derivatives and single-site Dyson edits."""

from collections.abc import Sequence

import numpy as np
from scipy.linalg import lu_factor, lu_solve

from bcs_pinn.experiments.inverse_design.substrate import (
    ComplexArray,
    OpenSubstrate,
    Positions,
    RealArray,
)

_PAULI = np.asarray(
    [[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], dtype=np.complex128
)
_MAGNETIC = np.zeros((3, 4, 4), dtype=np.complex128)
_MAGNETIC[:, :2, :2] = _PAULI
_MAGNETIC[:, 2:, 2:] = -_PAULI.conj()


def magnetic_blocks(moments: RealArray) -> ComplexArray:
    """Map exchange vectors Vm*S to site-ordered magnetic Nambu blocks."""
    return np.asarray(
        np.einsum("...c,cab->...ab", moments, _MAGNETIC), dtype=np.complex128
    )


def scattering_matrix(clean: ComplexArray, potential: ComplexArray) -> ComplexArray:
    """Return I - G0 V for a potential given as one 4x4 block per site."""
    n = len(potential)
    product: ComplexArray = np.einsum(
        "ria,iab->rib", clean.reshape(4 * n, n, 4), potential
    )
    matrix = -product.reshape(4 * n, 4 * n)
    matrix.flat[:: len(matrix) + 1] += 1
    return matrix


def projected_green(
    substrate: OpenSubstrate,
    positions: Positions,
    shifts: Sequence[complex],
    moments: RealArray,
) -> ComplexArray:
    """Return full Green blocks on sites kept for repeated local edits.

    Include probe sites and candidate sites for future placement with zero exchange.
    """
    sites = substrate.indices(positions)
    if moments.shape != (len(positions), 3) or not np.isfinite(moments).all():
        raise ValueError("provide one finite exchange vector per site")
    if len(shifts) == 0 or any(not np.isfinite(z) or z.imag <= 0 for z in shifts):
        raise ValueError("provide finite retarded shifts with positive broadening")
    potential = magnetic_blocks(moments)
    blocks = []
    for z in shifts:
        clean = substrate.project(z, substrate.kernel(z), sites, sites)
        blocks.append(np.linalg.solve(scattering_matrix(clean, potential), clean))
    return np.asarray(blocks, dtype=np.complex128)


def spectral_density(green: ComplexArray) -> RealArray:
    """Return orbital-resolved local spectral density in site-major Nambu order."""
    diagonal = green.diagonal(axis1=-2, axis2=-1)
    return np.asarray(-diagonal.imag.reshape(*diagonal.shape[:-1], -1, 4) / np.pi)


def edit_green(green: ComplexArray, site: int, delta_moment: RealArray) -> ComplexArray:
    """Apply a rank-four Dyson update with a change in one exchange vector.

    The site index refers to the order of the projected Green matrix. The input
    may contain multiple shifts and is never modified.
    """
    if green.ndim < 2 or green.shape[-2] != green.shape[-1] or green.shape[-1] % 4:
        raise ValueError("Green blocks must be square in the site-major Nambu basis")
    if not 0 <= site < green.shape[-1] // 4 or delta_moment.shape != (3,):
        raise ValueError("edit requires a valid site and one exchange vector")
    orbitals = slice(4 * site, 4 * site + 4)
    delta = magnetic_blocks(delta_moment)
    t = np.linalg.solve(
        np.eye(4) - delta @ green[..., orbitals, orbitals],
        np.broadcast_to(delta, (*green.shape[:-2], 4, 4)),
    )
    return green + green[..., :, orbitals] @ t @ green[..., orbitals, :]


class Scattering:
    """Cache the substrate blocks for one geometry, set of probes and shifts.

    Only the impurity block is factorized. Probe positions can overlap impurities
    and each probe measures the spin-summed electron LDOS.
    """

    def __init__(
        self,
        substrate: OpenSubstrate,
        impurities: Positions,
        probes: Positions,
        shifts: Sequence[complex],
    ) -> None:
        sites, readout = substrate.indices(impurities), substrate.indices(probes)
        if len(shifts) == 0 or any(not np.isfinite(z) or z.imag <= 0 for z in shifts):
            raise ValueError("provide finite retarded shifts with positive broadening")
        self.n_sites = sites.shape[1]
        self.n_probes = readout.shape[1]
        self._blocks: list[
            tuple[ComplexArray, ComplexArray, ComplexArray, RealArray]
        ] = []
        electron = (4 * np.arange(self.n_probes)[:, None] + np.arange(2)).ravel()
        for z in shifts:
            kernel = substrate.kernel(z)
            gpp = substrate.project(z, kernel, sites, sites)
            gpq = substrate.project(z, kernel, sites, readout)[:, electron]
            gqp = substrate.project(z, kernel, readout, sites)[electron, :]
            bare = np.asarray(
                [
                    substrate.project(z, kernel, point, point).diagonal()[:2].imag
                    for point in np.split(readout, self.n_probes, axis=1)
                ],
                dtype=np.float64,
            ).ravel()
            self._blocks.append((gpp, gpq, gqp, bare))

    def ldos(
        self, moments: RealArray, *, directions: RealArray | None = None
    ) -> tuple[RealArray, RealArray | None]:
        """Return LDOS and optional directional derivatives in exchange vectors.

        LDOS has shape (probe, shift). Each direction has the shape of moments
        (impurity, 3). Derivatives have shape (probe, shift, direction).
        """
        if moments.shape != (self.n_sites, 3) or not np.isfinite(moments).all():
            raise ValueError("provide one finite exchange vector per impurity")
        if directions is not None and (
            directions.ndim != 3
            or directions.shape[1:] != moments.shape
            or not np.isfinite(directions).all()
        ):
            raise ValueError("directions must have shape (direction, impurity, 3)")
        potential = magnetic_blocks(moments)
        derivatives = None if directions is None else magnetic_blocks(directions)
        ldos = np.empty((self.n_probes, len(self._blocks)))
        jacobian = (
            None if derivatives is None else np.empty((*ldos.shape, len(derivatives)))
        )
        for i, (gpp, gpq, gqp, bare) in enumerate(self._blocks):
            left = np.einsum(
                "qia,iab->qib", gqp.reshape(-1, self.n_sites, 4), potential
            ).reshape(gqp.shape)
            factor = lu_factor(
                scattering_matrix(gpp, potential), overwrite_a=True, check_finite=False
            )
            right = lu_solve(factor, gpq, check_finite=False)
            correction = np.einsum("qi,iq->q", left, right)
            ldos[:, i] = -(bare + correction.imag).reshape(-1, 2).sum(axis=1) / np.pi
            if derivatives is not None and jacobian is not None:
                # dG_QQ = G_QP dV G_PQ. The transpose solve retains the retarded z.
                dressed = (
                    gqp + lu_solve(factor, left.T, trans=1, check_finite=False).T @ gpp
                )
                response = np.einsum(
                    "qia,diab,ibq->qd",
                    dressed.reshape(-1, self.n_sites, 4),
                    derivatives,
                    right.reshape(self.n_sites, 4, -1),
                    optimize=True,
                )
                jacobian[:, i] = (
                    -response.imag.reshape(self.n_probes, 2, -1).sum(axis=1) / np.pi
                )
        return ldos, jacobian
