"""Check reduced scattering, spin derivatives and edits against direct BdG solves."""

import numpy as np
from numpy.typing import NDArray

from bcs_pinn.experiments.inverse_design.scattering import (
    Scattering,
    edit_green,
    magnetic_blocks,
    projected_green,
    spectral_density,
)
from bcs_pinn.experiments.inverse_design.substrate import OpenSubstrate
from bernd.hamiltonian import BdGParams, build_clean, build_impurity_terms
from bernd.impurities.impurity import Impurity
from bernd.lattice import Lattice
from bernd.spectrum.greens import greens_block


def test_ldos_and_derivatives_with_off_chain_and_overlapping_probes() -> None:
    """Validate mixed-spin and complex-gap LDOS with independent sparse LU."""
    lattice = Lattice(8, 5)
    params = BdGParams(mu=-3.42, delta=0.1 + 0.08j)
    substrate = OpenSubstrate(lattice, params)
    impurities = (Impurity(0, 4, phi=0.3, theta=1.2), Impurity(5, 3, phi=-0.8))
    sites = [(impurity.x, impurity.y) for impurity in impurities]
    strengths = np.array([1.3, 0.7])
    moments = strengths[:, None] * np.stack([impurity.spin for impurity in impurities])
    probe_positions = [(7, 0), (5, 3), (2, 1)]
    z = [0.021 + 0.013j, -0.052 + 0.013j]
    matrix = build_clean(lattice, params)
    for impurity, strength in zip(impurities, strengths, strict=True):
        magnetic, _ = build_impurity_terms(lattice, (impurity,))
        matrix += strength * magnetic
    exact = greens_block(
        matrix,
        [lattice.index(*p) for p in probe_positions],
        [x.real for x in z],
        z[0].imag,
    )
    spectra = -exact.diagonal(axis1=-2, axis2=-1).imag.reshape(2, 3, 4)[..., :2]
    scattering = Scattering(substrate, sites, probe_positions, z)
    direction = np.asarray([[[0.7, -0.2, 0.1], [0.1, 0.7, -0.6]]])
    ldos, jacobian = scattering.ldos(moments, directions=direction)
    np.testing.assert_allclose(ldos, spectra.sum(axis=-1).T / np.pi, atol=1e-12)
    h = 1e-5
    upper, _ = scattering.ldos(moments + h * direction[0])
    lower, _ = scattering.ldos(moments - h * direction[0])
    assert jacobian is not None
    np.testing.assert_allclose(jacobian[..., 0], (upper - lower) / (2 * h), atol=1e-8)


def test_projected_clean_and_rank_four_edits_match_fresh_full_solve() -> None:
    """Add, rotate and remove an impurity using a cached projected block."""
    lattice = Lattice(7, 4)
    params = BdGParams(mu=-3.13)
    substrate = OpenSubstrate(lattice, params)
    points = [(6, 3), (0, 0), (4, 2)]
    sites = [lattice.index(*point) for point in points]
    energies = [-0.089, 0.032]
    eta = 0.011
    shifts = [complex(energy, eta) for energy in energies]
    clean = projected_green(substrate, points, shifts, np.zeros((len(points), 3)))
    matrix = build_clean(lattice, params)
    np.testing.assert_allclose(
        clean, greens_block(matrix, sites, energies, eta), atol=1e-12
    )
    initial = np.asarray([0.9, 0.8, -0.2])
    final = np.asarray([-0.1, 0.4, 1.2])
    edited = edit_green(edit_green(clean, 1, initial), 1, final - initial)
    block: NDArray[np.complex128] = matrix.toarray()
    orbitals = slice(4 * sites[1], 4 * sites[1] + 4)
    block[orbitals, orbitals] += magnetic_blocks(final)
    selection = (4 * np.asarray(sites)[:, None] + np.arange(4)).ravel()
    for g, energy in zip(edited, energies, strict=True):
        full = np.linalg.inv(complex(energy, eta) * np.eye(len(block)) - block)
        np.testing.assert_allclose(g, full[np.ix_(selection, selection)], atol=1e-12)
    moments = np.zeros((len(points), 3))
    moments[1] = final
    np.testing.assert_allclose(
        projected_green(substrate, points, shifts, moments), edited, atol=1e-12
    )
    ldos, _ = Scattering(substrate, points, points, shifts).ldos(moments)
    np.testing.assert_allclose(
        spectral_density(edited)[..., :2].sum(axis=-1).T, ldos, atol=1e-12
    )
    np.testing.assert_allclose(edit_green(edited, 1, -final), clean, atol=1e-12)
