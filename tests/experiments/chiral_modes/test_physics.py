"""Check the chiral reduction and independent singular triplets."""

import numpy as np
import pytest


def test_chiral_svd_matches_full_bdg() -> None:
    pytest.importorskip("bernd.hamiltonian")
    from bcs_pinn.experiments.chiral_modes.physics import chiral_block, reference_svd
    from bernd.hamiltonian import BdGParams, build_hamiltonian
    from bernd.impurities.impurity import Impurity
    from bernd.lattice import Lattice

    lattice = Lattice(7, 5, "open")
    impurities = [Impurity(x, 2, theta=0.9 * x) for x in range(1, 5)]
    hamiltonian = build_hamiltonian(lattice, BdGParams(mu=-3.6), impurities, 1.5)
    block = chiral_block(hamiltonian)
    dense_values = np.linalg.eigvalsh(hamiltonian.toarray())
    expected = np.sort(dense_values[dense_values > 0])[:2]
    values, left, right = reference_svd(block)
    np.testing.assert_allclose(values, expected, atol=1e-12)
    np.testing.assert_allclose(block @ right, left * values, atol=1e-12)
    np.testing.assert_allclose(block.T @ left, right * values, atol=1e-12)
    with pytest.raises(ValueError, match="real BdG"):
        chiral_block(
            build_hamiltonian(
                lattice, BdGParams(mu=-3.6), [Impurity(2, 2, phi=0.9)], 1.5
            )
        )
