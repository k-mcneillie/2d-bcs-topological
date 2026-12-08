"""Recover a bounded helical configuration using partial LDOS."""

import numpy as np

from bcs_pinn.experiments.inverse_design.design import fit_spectra, helix, search_helix
from bcs_pinn.experiments.inverse_design.scattering import Scattering
from bcs_pinn.experiments.inverse_design.substrate import OpenSubstrate
from bcs_pinn.experiments.inverse_design.validation import (
    reference_ldos,
    reference_matrix,
)
from bernd.hamiltonian import BdGParams
from bernd.impurities.geometry import line
from bernd.lattice import Lattice


def test_search_recovers_parameters_and_blind_spectrum() -> None:
    """Fit two probes while validating an unseen probe with sparse LU."""
    substrate = OpenSubstrate(Lattice(15, 7), BdGParams(mu=-3.6, delta=0.16))
    sites = line(substrate.lattice, 9)
    probes = [sites[0], sites[3], (11, 4)]
    shifts = [-0.08 + 0.02j, 0.02j, 0.07 + 0.02j]
    scattering = Scattering(substrate, sites, probes, shifts)
    expected = np.array([1.47, 1.21])
    target = reference_ldos(
        substrate, reference_matrix(substrate, sites, expected), probes, shifts
    )
    mask = np.array([[True, True, True], [True, True, True], [False, False, False]])
    candidates, evaluations = search_helix(
        scattering,
        fit_spectra(target, mask),
        np.array([0.9, 1.0]),
        ((0.8, 1.8), (0.9, 1.5)),
        np.random.default_rng(82),
        generations=4,
    )
    answer = candidates[0].parameters
    assert evaluations > 1
    np.testing.assert_allclose(answer, expected, atol=1e-6)
    recovered, _ = scattering.ldos(helix(answer, len(sites))[0])
    np.testing.assert_allclose(recovered[~mask], target[~mask], atol=1e-6)
