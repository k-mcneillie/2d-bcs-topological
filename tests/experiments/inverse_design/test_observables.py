"""Validate subgap poles and Lloyd energy against a complete BdG spectrum."""

import numpy as np

from bcs_pinn.experiments.inverse_design.observables import (
    ground_state_shift,
    subgap_energies,
)
from bcs_pinn.experiments.inverse_design.scattering import magnetic_blocks
from bcs_pinn.experiments.inverse_design.substrate import OpenSubstrate
from bernd.hamiltonian import BdGParams, build_clean
from bernd.lattice import Lattice


def test_contour_and_subgap_poles_match_complete_bdg_spectrum() -> None:
    """Include nonuniform strengths and a noncoplanar magnetic configuration."""
    lattice = Lattice(7, 5)
    params = BdGParams(mu=-3, delta=0.3)
    substrate = OpenSubstrate(lattice, params)
    sites = [(0, 0), (3, 2), (6, 4), (6, 0)]
    moments = np.array([[1.3, 0, 0], [0.25, 1.0, 0.2], [-0.25, 0.1, 1.7], [0, 0, 0]])
    clean = build_clean(lattice, params).toarray()
    full = clean.copy()
    for (x, y), block in zip(sites, magnetic_blocks(moments), strict=True):
        site = lattice.index(x, y)
        orbitals = slice(4 * site, 4 * site + 4)
        full[orbitals, orbitals] += block
    poles = np.linalg.eigvalsh(full)[len(full) // 2 :]
    exact = -0.5 * (poles.sum() - np.linalg.eigvalsh(clean)[len(clean) // 2 :].sum())
    expected = poles[poles < substrate.gap]
    assert len(expected) >= 2
    np.testing.assert_allclose(subgap_energies(substrate, sites, moments), expected[:2])
    np.testing.assert_allclose(
        subgap_energies(substrate, sites, moments, count=8), expected
    )
    np.testing.assert_allclose(
        ground_state_shift(substrate, sites, moments), exact, atol=2e-8
    )
    assert subgap_energies(substrate, sites, np.zeros_like(moments)).size == 0


def test_exact_zero_is_counted_once_per_particle_hole_pair() -> None:
    """An isolated site admits an analytic level crossing exactly at zero."""
    substrate = OpenSubstrate(Lattice(1, 1), BdGParams(mu=0, delta=0.2))
    poles = subgap_energies(substrate, [(0, 0)], np.array([[0, 0, 0.2]]))
    np.testing.assert_array_equal(poles, [0.0])
