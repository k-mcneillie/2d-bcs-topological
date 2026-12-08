"""Controlled recovery, end-mode creation and transfer to open arcs."""

from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
from loguru import logger

from bcs_pinn.experiments.inverse_design.design import (
    Bounds,
    DesignResult,
    endpoint_loss,
    fit_spectra,
    helix,
    search_helix,
)
from bcs_pinn.experiments.inverse_design.observables import subgap_energies
from bcs_pinn.experiments.inverse_design.scattering import Scattering
from bcs_pinn.experiments.inverse_design.substrate import (
    OpenSubstrate,
    Positions,
    RealArray,
)
from bcs_pinn.experiments.inverse_design.validation import (
    end_modes,
    reference_ldos,
    reference_matrix,
)
from bcs_pinn.experiments.reporting import Scalar, write_table
from bernd.hamiltonian import BdGParams
from bernd.impurities.geometry import line, ring
from bernd.impurities.texture import optimal_pitch
from bernd.lattice import Lattice

type Row = dict[str, Scalar]

_PARAMS = BdGParams(mu=-3.6)
_PITCH = optimal_pitch(_PARAMS.t, _PARAMS.mu)
_BOUNDS: Bounds = ((0.4, 2.05), (0.68 * _PITCH, 1.33 * _PITCH))
_SHIFTS = tuple(complex(e, 0.004) for e in (-0.06, -0.032, 0, 0.032, 0.06))
_MAX_SPLITTING = 0.002
_MIN_GAP = 0.065
_MIN_END_WEIGHT = 0.68
_MIN_OFF_IMPURITY_WEIGHT = 0.15


def _relative_error(prediction: RealArray, target: RealArray) -> float:
    return float(np.linalg.norm(prediction - target) / np.linalg.norm(target))


def _mode_probes(sites: Positions) -> Positions:
    n = len(sites)
    return [sites[i] for i in (0, 2, n - 1, n - 3, n // 3, n // 2, 2 * n // 3)]


def _recovery(rng: np.random.Generator, generations: int, out: Path) -> list[Row]:
    substrate = OpenSubstrate(Lattice(200, 51), _PARAMS)
    sites = line(substrate.lattice, 150)
    probes = [sites[i] for i in (0, 49, 100, 149)] + [(74, 26)]
    shifts = tuple(complex(e, 0.009) for e in (-0.061, -0.028, 0, 0.037, 0.067))
    initial = np.array([1.1, 0.91 * _PITCH])
    known = np.array([1.58, 1.07 * _PITCH])
    mask = np.ones((len(probes), len(shifts)), dtype=bool)
    mask[-1, :] = False
    mask[:, -1] = False
    start = perf_counter()
    scattering = Scattering(substrate, sites, probes, shifts)
    setup = perf_counter() - start
    matrix = reference_matrix(substrate, sites, known)
    target = reference_ldos(substrate, matrix, probes, shifts)
    loss = fit_spectra(target, mask)
    start = perf_counter()
    candidates, evaluations = search_helix(
        scattering, loss, initial, _BOUNDS, rng, generations=generations
    )
    seconds = perf_counter() - start
    rows: list[Row] = []
    spectra: list[Row] = []
    for label, point in (("initial", initial), ("optimized", candidates[0].parameters)):
        moments, _ = helix(point, len(sites))
        fit, _ = scattering.ldos(moments)
        reference = reference_ldos(
            substrate, reference_matrix(substrate, sites, point), probes, shifts
        )
        held_out = _relative_error(reference[~mask], target[~mask])
        strength_error, pitch_error = np.abs(point - known)
        forward_error = _relative_error(fit, reference)
        rows.append(
            {
                "case": "helix_150",
                "method": label,
                "strength": float(point[0]),
                "pitch": float(point[1]),
                "strength_abs_error": float(strength_error),
                "pitch_abs_error": float(pitch_error),
                "measured_ldos_error": _relative_error(reference[mask], target[mask]),
                "held_out_ldos_error": held_out,
                "forward_relative_error": forward_error,
                "passed": bool(
                    strength_error < 0.005
                    and pitch_error < 0.005
                    and held_out < 0.01
                    and forward_error < 1e-9
                ),
                "setup_seconds": setup,
                "search_seconds": seconds if label == "optimized" else 0.0,
                "evaluations": evaluations if label == "optimized" else 0,
            }
        )
        for j, (x, y) in enumerate(probes):
            for k, z in enumerate(shifts):
                spectra.append(
                    {
                        "method": label,
                        "probe_x": x,
                        "probe_y": y,
                        "energy": z.real,
                        "eta": z.imag,
                        "used_in_fit": bool(mask[j, k]),
                        "target_ldos": float(target[j, k]),
                        "reduced_ldos": float(fit[j, k]),
                        "reference_ldos": float(reference[j, k]),
                    }
                )
    write_table(out / "recovery.csv", rows)
    write_table(out / "recovery_spectra.csv", spectra)
    _save_structure(out / "helix_150.csv", sites, candidates[0].parameters)
    return rows


def _check_modes(
    substrate: OpenSubstrate,
    sites: Positions,
    result: DesignResult,
    case: str,
    method: str,
    variant: str = "nominal",
) -> Row:
    checked_sites = list(sites)
    spin_defect = 0.0
    if variant == "spin_defect":
        spin_defect = 0.15
    if variant == "site_defect":
        middle = len(sites) // 2
        x, y = sites[middle]
        # Move one interior atom to an empty neighbour; no endpoint is changed.
        checked_sites[middle] = next(
            point
            for point in ((x, y + 1), (x, y - 1), (x + 1, y), (x - 1, y))
            if point not in sites
            and 0 <= point[0] < substrate.lattice.nx
            and 0 <= point[1] < substrate.lattice.ny
        )
    matrix = reference_matrix(
        substrate, checked_sites, result.parameters, spin_defect=spin_defect
    )
    signature = end_modes(substrate, matrix, checked_sites)
    # The nominal target determines the ranking. Defects allow a wider splitting.
    passed = (
        signature.splitting <= (_MAX_SPLITTING if variant == "nominal" else 0.01)
        and signature.gap >= _MIN_GAP
        and signature.end_weight >= _MIN_END_WEIGHT
        and signature.off_impurity_weight >= _MIN_OFF_IMPURITY_WEIGHT
    )
    return {
        "case": case,
        "method": method,
        "variant": variant,
        "nx": substrate.lattice.nx,
        "ny": substrate.lattice.ny,
        "impurities": len(sites),
        "strength": float(result.parameters[0]),
        "pitch": float(result.parameters[1]),
        "objective": result.loss,
        **asdict(signature),
        "passed": passed,
    }


def _controls(
    substrate: OpenSubstrate,
    sites: Positions,
    cases: list[DesignResult],
    label: str,
    initial: RealArray,
) -> tuple[DesignResult, list[Row]]:
    checked = [
        _check_modes(
            substrate,
            sites,
            result,
            label,
            "initial"
            if np.array_equal(result.parameters, initial)
            else f"candidate_{i}",
        )
        for i, result in enumerate(cases)
    ]
    perturbations: list[Row] = []
    for row, result in zip(checked, cases, strict=True):
        if row["method"] == "initial" or not row["passed"]:
            continue
        defects = [
            _check_modes(substrate, sites, result, label, str(row["method"]), variant)
            for variant in ("spin_defect", "site_defect")
        ]
        perturbations.extend(defects)
        if all(defect["passed"] for defect in defects):
            row["method"] = "optimized"
            for defect in defects:
                defect["method"] = "optimized"
            return result, checked + perturbations
    return cases[0], checked + perturbations


def _save_structure(path: Path, sites: Positions, parameters: RealArray) -> None:
    moments, _ = helix(parameters, len(sites))
    write_table(
        path,
        [
            {"x": x, "y": y, "vm_sx": float(sx), "vm_sy": float(sy), "vm_sz": float(sz)}
            for (x, y), (sx, sy, sz) in zip(sites, moments, strict=True)
        ],
    )


def _verify_projected_modes(
    substrate: OpenSubstrate, sites: Positions, design: DesignResult, row: Row
) -> None:
    moments, _ = helix(design.parameters, len(sites))
    ceiling = substrate.gap * (1 - 1e-7)
    poles = subgap_energies(substrate, sites, moments, ceiling=ceiling)
    expected = [
        float(row[key]) for key in ("splitting", "gap") if float(row[key]) < ceiling
    ]
    if len(poles) != len(expected) or not np.allclose(
        poles, expected, rtol=1e-4, atol=1e-8
    ):
        raise RuntimeError(f"Impurity poles {poles} disagree with full BdG {expected}")


def _mode_search(
    rng: np.random.Generator, generations: int, out: Path
) -> tuple[list[Row], list[Row]]:
    substrate = OpenSubstrate(Lattice(58, 25), _PARAMS)
    sites = line(substrate.lattice, 40)
    initial = np.array([0.45, _PITCH])
    probes = _mode_probes(sites)
    start = perf_counter()
    scattering = Scattering(substrate, sites, probes, _SHIFTS)
    setup = perf_counter() - start
    start = perf_counter()
    cases, evaluations = search_helix(
        scattering,
        endpoint_loss(2, 2, ldos_scale=2.0),
        initial,
        _BOUNDS,
        rng,
        generations=generations,
    )
    straight, rows = _controls(substrate, sites, cases, "straight_40", initial)
    timing: list[Row] = [
        {
            "case": "straight_40",
            "setup_seconds": setup,
            "search_and_check_seconds": perf_counter() - start,
            "evaluations": evaluations,
        }
    ]
    _save_structure(out / "straight_40.csv", sites, straight.parameters)
    straight_row = next((row for row in rows if row["method"] == "optimized"), None)
    if straight_row is None:
        return rows, timing
    _verify_projected_modes(substrate, sites, straight, straight_row)
    target = reference_ldos(
        substrate,
        reference_matrix(substrate, sites, straight.parameters),
        probes,
        _SHIFTS,
    )

    arc_substrate = OpenSubstrate(Lattice(37, 60), _PARAMS)
    for radius, removed in ((18, 75), (32, 86)):
        label = f"arc_r{radius}"
        arc = ring(arc_substrate.lattice, radius, removed)
        start = perf_counter()
        scattering = Scattering(arc_substrate, arc, _mode_probes(arc), _SHIFTS)
        setup = perf_counter() - start
        start = perf_counter()
        cases, evaluations = search_helix(
            scattering,
            fit_spectra(target),
            straight.parameters,
            _BOUNDS,
            rng,
            generations=generations,
        )
        optimized, checks = _controls(
            arc_substrate, arc, cases, label, straight.parameters
        )
        rows.extend(checks)
        timing.append(
            {
                "case": label,
                "setup_seconds": setup,
                "search_and_check_seconds": perf_counter() - start,
                "evaluations": evaluations,
            }
        )
        _save_structure(out / f"{label}.csv", arc, optimized.parameters)
        certified = next((row for row in checks if row["method"] == "optimized"), None)
        if certified is not None:
            _verify_projected_modes(arc_substrate, arc, optimized, certified)
    return rows, timing


def benchmark(rng: np.random.Generator, generations: int, out: Path) -> bool:
    """Run and record the three controls, returning whether they all passed."""
    recovery = _recovery(rng, generations, out)
    logger.info("Long-helix recovery | {}", recovery[-1])
    modes, timings = _mode_search(rng, generations, out)
    write_table(out / "end_modes.csv", modes)
    write_table(out / "timing.csv", timings)
    optimized = {
        row["case"]
        for row in modes
        if row["method"] == "optimized"
        and row["variant"] == "nominal"
        and row["passed"]
    }
    logger.info(
        "Certified endpoint designs | {}", ", ".join(sorted(map(str, optimized)))
    )
    trivial = next(
        row
        for row in modes
        if row["case"] == "straight_40" and row["method"] == "initial"
    )
    return bool(
        recovery[-1]["passed"]
        and not trivial["passed"]
        and "straight_40" in optimized
        and optimized.intersection({"arc_r18", "arc_r32"})
    )
