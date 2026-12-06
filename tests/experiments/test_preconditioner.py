"""Checks for complex source linearity and the verified inverse action."""

import numpy as np
import pytest
import torch
from scipy.sparse.linalg import splu


def test_scattering_and_learned_gmres_match_lu() -> None:
    pytest.importorskip("bernd.hamiltonian")
    from bcs_pinn.experiments.cases import build_case
    from bcs_pinn.experiments.preconditioner import (
        PreconditionerNetwork,
        build_applications,
        exact_scattering,
        shifted_matrix,
        solve_gmres,
    )

    rng = np.random.default_rng(10)
    case = build_case(rng, "solve", "helix", 9, 7, length=4, vm=0.7)
    matrix = shifted_matrix(case, 0.04 + 0.03j)
    model = PreconditionerNetwork()
    x, y = (
        rng.normal(size=matrix.shape[0]) + 1j * rng.normal(size=matrix.shape[0])
        for _ in range(2)
    )
    clean, cold, _, _ = build_applications(model, case, 0.04 + 0.03j)
    np.testing.assert_allclose(cold(x), clean(x), atol=1e-12)
    with torch.no_grad():
        assert model.output.bias is not None
        model.output.bias.fill_(0.025)
    _, learned, _, _ = build_applications(model, case, 0.04 + 0.03j)
    assert np.linalg.norm(learned(x) - clean(x)) > 0
    np.testing.assert_allclose(learned(2j * x - y), 2j * learned(x) - learned(y))
    reference = splu(matrix).solve(x)
    np.testing.assert_allclose(exact_scattering(case, clean)(x), reference, atol=1e-12)
    value, history, info = solve_gmres(matrix, x, learned)
    assert info == 0
    assert len(history) > 0
    assert np.linalg.norm(matrix @ value - x) / np.linalg.norm(x) < 1e-8
    np.testing.assert_allclose(value, reference, rtol=1e-7, atol=1e-8)
