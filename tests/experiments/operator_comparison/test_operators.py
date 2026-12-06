"""Checks for shared source linearity and the exact Galerkin projection."""

from dataclasses import replace

import numpy as np
import pytest
import torch


@pytest.mark.parametrize("name", ["grid", "gnn", "transformer", "ngo", "fno"])
@pytest.mark.parametrize("tuned", [False, True])
def test_learned_actions_are_complex_linear_and_trainable(
    name: str, tuned: bool
) -> None:
    pytest.importorskip("bernd.hamiltonian")
    from bcs_pinn.experiments.cases import build_case
    from bcs_pinn.experiments.operator_comparison.operators import (
        LearnedOperator,
        make_query,
        prepare_problem,
        residual_loss,
    )
    from bcs_pinn.experiments.operator_comparison.training import sources

    torch.manual_seed(8)
    case = build_case(np.random.default_rng(8), "tiny", "helix", 9, 7, length=4)
    problem = prepare_problem(case)
    model = LearnedOperator(name, 4, tuned=tuned)
    source = sources(case, int(case.sites[0]))
    query = make_query(problem, 0.031 + 0.025j, source)
    combo = make_query(problem, query.z, 2j * source[:, 0] - source[:, 1])
    with torch.no_grad():
        basis = model.encode(problem)
        result = model(problem, query, basis).reshape(-1, 2)
        actual = model(problem, combo, basis).reshape(-1)
    torch.testing.assert_close(actual, 2j * result[:, 0] - result[:, 1])
    if tuned and name in ("ngo", "fno"):
        from bcs_pinn.experiments.preconditioner import shifted_matrix

        residual = (shifted_matrix(case, query.z) @ result.numpy() - source).reshape(
            *case.shape, 4, 2
        )
        np.testing.assert_allclose(
            residual[case.features[4].numpy() == 0], 0, atol=1e-11
        )

    loss = residual_loss(model, problem, query)
    assert torch.isfinite(loss)
    loss.backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for g in gradients)
    assert any(g.abs().max() > 0 for g in gradients)


def test_projected_correction_has_orthogonal_residual() -> None:
    pytest.importorskip("bernd.hamiltonian")
    from bcs_pinn.experiments.cases import build_case
    from bcs_pinn.experiments.operator_comparison.operators import (
        coarse_action,
        make_query,
        prepare_problem,
        project_hamiltonian,
    )
    from bcs_pinn.experiments.operator_comparison.refinement import random_basis
    from bcs_pinn.experiments.operator_comparison.training import sources
    from bcs_pinn.experiments.preconditioner import shifted_matrix

    rng = np.random.default_rng(19)
    case = build_case(rng, "coarse", "fm", 9, 7, length=4)
    problem = prepare_problem(case)
    basis = random_basis(problem, 6, rng)
    b = sources(case, int(case.sites[0]))
    query = make_query(problem, 0.031 + 0.025j, b)
    result = coarse_action(basis, query).numpy().reshape(b.shape)
    residual = b - shifted_matrix(case, query.z) @ result
    columns = basis.vectors.numpy().reshape(-1, 6)
    np.testing.assert_allclose(columns.conj().T @ residual, 0, atol=1e-11)
    minimum = project_hamiltonian(problem, basis.vectors, minimum_residual=True)
    corrected = coarse_action(minimum, query).numpy().reshape(b.shape)
    before = query.scattering.norm().item()
    assert np.linalg.norm(shifted_matrix(case, query.z) @ corrected - b) <= before


def test_graph_edges_hold_exact_clean_site_blocks() -> None:
    pytest.importorskip("bernd.hamiltonian")
    from bcs_pinn.experiments.bdg import apply_clean
    from bcs_pinn.experiments.cases import build_case
    from bcs_pinn.experiments.operator_comparison.operators import prepare_problem

    case = build_case(np.random.default_rng(20), "edges", "double", 9, 7, length=4)
    problem = prepare_problem(case)
    trace = np.zeros((case.lattice.n_sites, 4, 4), dtype=np.complex128)
    row = 1
    trace[case.sites[row]] = np.eye(4)
    clean = apply_clean(trace.reshape(*case.shape, 4, 4), problem.lift.numpy())
    peers = case.sites[problem.graph.neighbours[row].numpy()]
    edges = problem.graph.edges[row].numpy()
    actual = (edges[:, 2:18] + 1j * edges[:, 18:]).reshape(-1, 4, 4)
    np.testing.assert_allclose(actual, clean.reshape(trace.shape)[peers], atol=1e-7)


def test_ngo_recovers_clean_limit() -> None:
    pytest.importorskip("bernd.hamiltonian")
    from bcs_pinn.experiments.cases import build_case
    from bcs_pinn.experiments.operator_comparison.operators import (
        LearnedOperator,
        make_query,
        prepare_problem,
    )
    from bcs_pinn.experiments.operator_comparison.training import sources
    from bernd.hamiltonian import build_clean

    case = build_case(np.random.default_rng(18), "clean", "helix", 9, 7, length=4)
    clean = replace(
        case,
        potential=np.zeros_like(case.potential),
        matrix=build_clean(case.lattice, case.params),
    )
    problem = prepare_problem(clean)
    query = make_query(problem, 0.031 + 0.025j, sources(clean, int(clean.sites[0])))
    model = LearnedOperator("ngo", 4)
    torch.testing.assert_close(
        model(problem, query, model.encode(problem)), query.clean
    )
