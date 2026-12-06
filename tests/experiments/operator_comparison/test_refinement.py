"""Check impurity-space refinement against the full shifted solve."""

import numpy as np
import pytest
from scipy.sparse.linalg import splu


def test_impurity_refinement_gives_full_lattice_solution() -> None:
    pytest.importorskip("bernd.hamiltonian")
    from bcs_pinn.experiments.cases import build_case
    from bcs_pinn.experiments.operator_comparison.operators import (
        make_query,
        prepare_problem,
    )
    from bcs_pinn.experiments.operator_comparison.refinement import ImpurityRefiner
    from bcs_pinn.experiments.operator_comparison.training import sources
    from bcs_pinn.experiments.preconditioner import shifted_matrix

    case = build_case(np.random.default_rng(12), "refine", "helix", 9, 7, length=4)
    problem = prepare_problem(case)
    b = sources(case, int(case.sites[0]))[:, 0]
    query = make_query(problem, 0.02 + 0.03j, b)
    clean = query.clean.reshape(-1).numpy()
    refiner = ImpurityRefiner(problem, query.inverse.numpy())
    matrix = shifted_matrix(case, query.z)
    actual, iterations, info = refiner.solve(b, clean, clean)
    assert info == 0 and iterations > 0
    assert np.linalg.norm(matrix @ actual - b) < 1e-8
    np.testing.assert_allclose(actual, splu(matrix).solve(b), atol=1e-8)
