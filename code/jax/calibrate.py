"""Calibrate productivity and leisure weight to the Plan 2 measurement specification."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import platform
import shlex
import sys
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
from itertools import combinations
from pathlib import Path

import jax
import numpy as np
from blinder_weiss.calibration import (
    DISTINCT_LOG_DISTANCE,
    LOG_PARAMETER_TOLERANCE,
    MOMENT_TOLERANCES,
    OUTER_OPTIONS,
    PARAMETERS,
    SPEC_PATH,
    SYNTHETIC_ID,
    UNITS,
    Search,
    read_bounds,
    read_spec,
    read_targets,
)
from blinder_weiss.diagnostics import late_mean_hours
from blinder_weiss.identification import FIT_UNITS, predict_pilot_moments, refine_pilot_prediction
from blinder_weiss.model import benchmark_params
from blinder_weiss.solver import SolverConfig
from parameter_identification import MESH_TOLERANCES, describe, json_safe, write_csv, write_json

TRUTH = (0.2213, 0.994)


def provenance(args):
    return {
        "command": shlex.join([sys.executable, *sys.argv]),
        "versions": {
            "python": platform.python_version(),
            **{pkg: version(pkg) for pkg in ("jax", "jaxlib", "scipy", "numpy", "cyipopt")},
        },
        "environment": {
            key: os.environ.get(key)
            for key in (
                "LD_LIBRARY_PATH",
                "JAX_PLATFORMS",
                "OPENBLAS_NUM_THREADS",
                "OMP_NUM_THREADS",
            )
        },
        "jax_backend": jax.default_backend(),
        "jax_enable_x64": jax.config.read("jax_enable_x64"),
        "solver": asdict(SolverConfig(intervals=args.intervals, scale_slsqp_variables=True)),
        "benchmark": benchmark_params()._asdict(),
    }


def generate(args):
    spec = read_spec(args.measurement_spec)
    destination = args.output / "measurement_spec.json"
    if destination.exists() and read_spec(destination)["data_kind"] != "synthetic":
        raise ValueError(f"Synthetic generation would overwrite {destination}")
    pred = predict_pilot_moments(*TRUTH, intervals=args.intervals, include_holdout=True)
    if pred.failure:
        raise ValueError(f"Synthetic generation failed: {pred.failure}")
    values = pred.fit | pred.holdout
    if any(not math.isfinite(values[k]) for k in UNITS):
        raise ValueError("Undefined synthetic target")
    generation = {
        "parameters": dict(zip(PARAMETERS, TRUTH, strict=True)),
        "intervals": args.intervals,
    }
    write_json(
        destination,
        {
            **spec,
            "spec_id": SYNTHETIC_ID,
            "data_kind": "synthetic",
            "generation": generation,
        },
    )
    write_csv(
        args.output / "targets.csv",
        [
            {
                "spec_id": SYNTHETIC_ID,
                "moment_id": k,
                "role": "fit" if k in FIT_UNITS else "holdout",
                "value": values[k],
                "se": "",
                "unit": UNITS[k],
                "n": 1,
            }
            for k in UNITS
        ],
    )
    write_json(
        args.output / "generation.json",
        {
            **provenance(args),
            "data_kind": "synthetic",
            **generation,
            "path": describe(pred),
        },
    )


def parse_scales(entries):
    scales = {}
    for item in entries:
        key, sep, value = item.partition("=")
        if not sep or key in scales:
            raise ValueError(f"Expected one --scale MOMENT_ID=VALUE per moment, got {item}")
        scales[key] = float(value)
    return scales


def comparison_rows(spec, targets, estimate):
    p = estimate.prediction
    try:
        holdout = late_mean_hours(p.selected.path)
    except ValueError:
        holdout = None
    rows = []
    for key in UNITS:
        t = targets[key]
        value = p.fit[key] if key in FIT_UNITS else holdout
        raw = value - t.value if value is not None and math.isfinite(value) else None
        rows.append(
            {
                "data_kind": spec["data_kind"],
                "spec_id": spec["spec_id"],
                "intervals": estimate.intervals,
                "moment_id": key,
                "role": "fit" if key in FIT_UNITS else "holdout",
                "unit": UNITS[key],
                "n": t.n,
                "target": t.value,
                "se": t.se,
                "scale": t.scale,
                "scale_source": t.scale_source,
                "prediction": value if raw is not None else None,
                "raw_residual": raw,
                "standardized_residual": raw / t.scale if raw is not None and t.scale else None,
            }
        )
    return rows


def mesh_comparison(coarse, fine):
    row = {"search": coarse.summary(), "refinement": fine.summary()}
    if fine.failure:
        return row | {"material": True}
    delta = {k: fine.prediction.fit[k] - coarse.prediction.fit[k] for k in FIT_UNITS}
    old, new = (e.prediction.selected.path for e in (coarse, fine))
    time = np.linspace(0, old.params.horizon, 281)
    shifts = [
        np.interp(time, new.time, getattr(new, k)) - np.interp(time, old.time, getattr(old, k))
        for k in ("hours", "training_time")
    ]
    rms = float(np.sqrt(np.mean(np.square(shifts))))
    norm_change = math.sqrt(fine.objective) - math.sqrt(coarse.objective)
    return row | {
        "fit_change": delta,
        "change_in_weighted_distance": norm_change,
        "control_rms_change": rms,
        "material": (
            any(abs(delta[k]) > MESH_TOLERANCES[k] for k in FIT_UNITS)
            or abs(norm_change) > 1
            or rms > 0.05
        ),
    }


def mesh_ranges(checks):
    """Observed ranges over eligible checked candidates on the two meshes."""
    runs = [c[mesh] for c in checks for mesh in ("search", "refinement") if not c[mesh]["failure"]]
    values = {"objective": [r["objective"] for r in runs]}
    values.update({k: [r["fit"][k] for r in runs] for k in FIT_UNITS})
    values.update({k: [r[k] for r in runs] for k in PARAMETERS})
    return {k: [min(v), max(v)] for k, v in values.items()}


def materially_distinct(pair, other):
    return max(abs(np.log(np.asarray(pair) / other))) >= DISTINCT_LOG_DISTANCE


def competitive_points(search, finalists):
    winner = finalists[0]
    fitted = search.fitted
    repeat_radius = math.hypot(*(fitted[k].standardize(MOMENT_TOLERANCES[k]) for k in FIT_UNITS))
    mesh_radius = math.hypot(*(fitted[k].standardize(MESH_TOLERANCES[k]) for k in FIT_UNITS))
    near = [
        e
        for e in sorted(search.cache.values(), key=lambda e: e.distance)
        if e.objective is not None
        and e.distance <= winner.distance + repeat_radius
        and materially_distinct(e.pair, winner.pair)
    ]
    # Each materially distinct finalist whose ranking could reverse, plus any numerically
    # tied search point. Keep the best representative of each log-parameter neighborhood.
    competing = [winner]
    for e in sorted(finalists[1:] + near, key=lambda e: e.distance):
        if e.distance <= winner.distance + 2 * mesh_radius and all(
            materially_distinct(e.pair, other.pair) for other in competing
        ):
            competing.append(e)
    return competing, near


def recovery(spec, winner, targets):
    generation = spec["generation"]
    truth = [generation["parameters"][k] for k in PARAMETERS]
    errors = np.log(np.asarray(winner.pair) / truth)
    residuals = {k: winner.prediction.fit[k] - targets[k].value for k in FIT_UNITS}
    same_mesh = winner.intervals == generation["intervals"]
    return {
        "generating_parameters": generation["parameters"],
        "generation_intervals": generation["intervals"],
        "log_parameter_errors": dict(zip(PARAMETERS, errors, strict=True)),
        "raw_residuals": residuals,
        "same_mesh_passed": (
            bool(
                max(abs(errors)) <= LOG_PARAMETER_TOLERANCE
                and all(abs(residuals[k]) <= MOMENT_TOLERANCES[k] for k in FIT_UNITS)
            )
            if same_mesh
            else None
        ),
    }


def fit(args):
    spec = read_spec(args.measurement_spec)
    targets = read_targets(args.targets, spec, parse_scales(args.scale))
    bounds = read_bounds(args.identification)
    manifest = {
        **provenance(args),
        "data_kind": spec["data_kind"],
        "spec_id": spec["spec_id"],
        "measurement_spec": spec,
        "bounds": bounds,
        "targets": {k: asdict(v) for k, v in targets.items()},
        "inputs_sha256": {
            str(p): sha256(p.read_bytes()).hexdigest()
            for p in (args.measurement_spec, args.targets, args.identification)
            if p
        },
        "outer_method": "bounded COBYQA in normalized log parameters",
        "optimizer_objective": "log1p(sum of squared standardized fit residuals)",
        "optimizer_options": {**OUTER_OPTIONS, "maxfev": args.max_evals},
        "failure_penalty_on_optimizer_scale": 1e6,
        "grid_points_per_axis": 3,
        "outer_starts": 3,
        "max_evals_per_start": args.max_evals,
        "recovery_log_parameter_tolerance": LOG_PARAMETER_TOLERANCE,
        "recovery_moment_tolerances": MOMENT_TOLERANCES,
        "distinct_log_parameter_distance": DISTINCT_LOG_DISTANCE,
        "mesh_tolerances": MESH_TOLERANCES,
    }
    # Superseding a run must not leave an old winner beside a new failed evaluation log.
    for name in ("result.json", "moments.csv"):
        (args.output / name).unlink(missing_ok=True)
    write_json(args.output / "settings.json", manifest)
    with (args.output / "evaluations.jsonl").open("w", buffering=1) as stream:

        def record(row):
            line = json_safe({"data_kind": spec["data_kind"], **row})
            stream.write(json.dumps(line, allow_nan=False) + "\n")

        search = Search(targets, bounds, args.intervals, record)
        finalists, outcomes = search.run(args.max_evals)
        winner = finalists[0]
        competing, near = competitive_points(search, finalists)
        mesh_checks = []
        fine_winner = None
        if args.intervals == 48:
            for e in competing:
                fine = search.evaluate(
                    e.pair, "mesh_verification", intervals=96, refine_from=e.prediction
                )
                mesh_checks.append(mesh_comparison(e, fine))
                if e is winner and fine.failure is None:
                    fine_winner = fine
            if fine_winner is not None:
                for check in mesh_checks[1:]:
                    value = check["refinement"]["objective"]
                    if value is not None and value < fine_winner.objective:
                        check["rank_reversal"] = True
                        check["material"] = True

    # Freeze the fitted pair before computing or comparing any holdout prediction.
    table = comparison_rows(spec, targets, winner)
    if fine_winner is not None:
        table.extend(comparison_rows(spec, targets, fine_winner))
    write_csv(args.output / "moments.csv", table)
    result = {
        "data_kind": spec["data_kind"],
        "spec_id": spec["spec_id"],
        "winner": winner.summary(),
        "boundary": {
            k: [
                side
                for side, limit in zip(("lower", "upper"), bounds[k], strict=True)
                if abs(math.log(x / limit)) < 1e-5
            ]
            for k, x in zip(PARAMETERS, winner.pair, strict=True)
        },
        "outer_results": outcomes,
        "verified_finalists": [e.summary() for e in finalists],
        "converged": any(o["success"] and o["returned"] == winner.pair for o in outcomes),
        "near_minima": [e.summary() for e in near],
        "mesh_checks": mesh_checks,
        "observed_numerical_range": mesh_ranges(mesh_checks) if mesh_checks else None,
        "mesh_status": (
            "unresolved"
            if any(r["material"] for r in mesh_checks)
            else "verified"
            if mesh_checks
            else "searched at 96"
        ),
        "cache_hits": search.cache_hits,
        "failed_search_evaluations": sum(e.objective is None for e in search.cache.values()),
        "moments": table,
    }
    if spec["data_kind"] == "synthetic":
        result["recovery"] = recovery(spec, winner, targets)
    write_json(args.output / "result.json", result)
    print(
        f"{spec['data_kind']} fit at {winner.pair}, objective {winner.objective:.8g}, "
        f"converged={result['converged']}, mesh={result['mesh_status']}"
    )
    if result.get("recovery", {}).get("same_mesh_passed") is False:
        raise ValueError("Same-mesh synthetic recovery missed its prespecified tolerances")
    if not result["converged"]:
        raise ValueError("Best verified point has no converged outer run. See result.json")


def stress(args):
    # This probe stays outside the identified search and has no target-based path selection.
    rows = []
    for a in (0.209, 0.210, 0.210468, 0.211):
        coarse = predict_pilot_moments(a, 1.0)
        rows.append(
            {
                "human_capital_productivity": a,
                "leisure_weight": 1.0,
                "meshes": [describe(coarse), describe(refine_pilot_prediction(coarse))],
            }
        )
    ties = []
    for left, right in combinations(rows, 2):
        for lo, hi in zip(left["meshes"], right["meshes"], strict=True):
            if lo["failure"] or hi["failure"]:
                continue
            delta = {k: hi["fit"][k] - lo["fit"][k] for k in FIT_UNITS}
            if all(abs(delta[k]) <= MESH_TOLERANCES[k] for k in FIT_UNITS):
                ties.append(
                    {
                        "intervals": lo["intervals"],
                        "leisure_weight": 1.0,
                        "productivity_pair": [
                            left["human_capital_productivity"],
                            right["human_capital_productivity"],
                        ],
                        "fit_difference": delta,
                    }
                )
    write_json(
        args.output / "stress.json",
        {
            **provenance(args),
            "data_kind": "synthetic",
            "points": rows,
            "resolution": MESH_TOLERANCES,
            "indistinguishable_at_mesh_resolution": ties,
        },
    )
    if any(m["failure"] for row in rows for m in row["meshes"]):
        raise ValueError("Stress probe has a failed evaluation. See stress.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for name, func in (("generate", generate), ("fit", fit), ("stress", stress)):
        cmd = sub.add_parser(
            name,
            help={
                "generate": "write labeled synthetic targets at the off-grid truth",
                "fit": "fit Plan 2 survey or labeled synthetic targets",
                "stress": "compare competing lifecycle paths outside the identified rectangle",
            }[name],
        )
        cmd.set_defaults(func=func, intervals=48)
        cmd.add_argument("--output", type=Path, required=True)
        if name != "stress":
            cmd.add_argument("--intervals", type=int, choices=[48, 96], default=48)
            cmd.add_argument(
                "--measurement-spec",
                type=Path,
                default=SPEC_PATH if name == "generate" else None,
                required=name == "fit",
            )
        if name == "fit":
            cmd.add_argument("--targets", type=Path, required=True)
            cmd.add_argument("--scale", action="append", default=[], metavar="MOMENT_ID=VALUE")
            cmd.add_argument("--identification", type=Path, help="Plan 3 specification.json")
            cmd.add_argument(
                "--max-evals", type=int, default=80, help="COBYQA evaluations per outer start"
            )
    args = parser.parse_args()
    if getattr(args, "max_evals", 80) < 6:
        parser.error("--max-evals must be at least 6")
    try:
        args.output.mkdir(parents=True, exist_ok=True)
        directory = os.open(args.output, os.O_RDONLY)
        try:
            # Serialize writers to the same output, including reruns after a failed fit.
            fcntl.flock(directory, fcntl.LOCK_EX)
            args.func(args)
        finally:
            os.close(directory)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
