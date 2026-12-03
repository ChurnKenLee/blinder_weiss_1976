from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from blinder_weiss import (
    MultistartResult,
    PathCandidate,
    SolverConfig,
    benchmark_params,
    diagnose_path,
    identification,
    pilot_moments,
    predict_pilot_moments,
    solve_lifecycle,
    solve_lifecycle_multistart,
)
from blinder_weiss.diagnostics import late_mean_hours
from blinder_weiss.model import dynamics
from blinder_weiss.solver import _CollocationFunctions, _prefer_slsqp_restart
from scipy.optimize import OptimizeResult


@pytest.fixture(scope="module")
def coarse_solution():
    return solve_lifecycle(
        config=SolverConfig(
            intervals=8,
            scheme="hermite-simpson",
            max_iterations=1_000,
        )
    )


def test_coarse_solver_is_feasible_and_respects_bounds(coarse_solution) -> None:
    result = coarse_solution
    assert result.success, result.message
    assert result.max_constraint_violation < 1e-7
    assert np.min(result.assets) >= result.params.asset_floor - 1e-9
    assert np.min(result.consumption) > 0.0
    assert np.all(result.training_time >= -1e-9)
    assert np.all(result.training_time <= result.hours + 1e-8)


def test_coarse_solver_generates_the_four_lifecycle_regimes(coarse_solution) -> None:
    result = coarse_solution
    diagnostics = diagnose_path(result, independent_integration=False)
    assert diagnostics.accepted_success, diagnostics.failed_checks
    assert diagnostics.projected_kkt_residual < 1e-4
    assert diagnostics.minimum_collocation_path_assets >= result.params.asset_floor - 1e-8
    assert diagnostics.normal_regime_order
    assert diagnostics.regime_sequence == (
        "schooling → on-the-job training → pure work → retirement"
    )
    assert result.investment_share[0] > 1.0 - 1e-5
    assert result.hours[-1] < 1e-4


def test_roundoff_outside_retirement_cone_has_bounded_derivatives() -> None:
    # Hours and training at the rejected 24-interval warm restart, year 70.
    control = jnp.array([1.0, 5.92098e-18, 1.44077e-15])
    params = benchmark_params()
    jac = jax.jacrev(lambda u: dynamics(jnp.zeros(2), u, params))(control)
    slope = np.sqrt(1.25) - 0.5
    expected = 2 * slope * (slope + 0.5)
    np.testing.assert_allclose(jac[0, 1:], [expected, -expected], rtol=1e-13)


def test_reconstructs_stale_multipliers_at_same_decision(coarse_solution) -> None:
    stale = OptimizeResult(coarse_solution.optimizer_result)
    stale.multipliers = np.zeros_like(stale.multipliers)
    result = replace(coarse_solution, optimizer_result=stale)
    diagnostics = diagnose_path(result, independent_integration=False)
    assert diagnostics.accepted_success, diagnostics.failed_checks
    assert diagnostics.projected_kkt_residual < 1e-4


def test_near_tied_restart_cannot_displace_stationary_incumbent() -> None:
    # Both candidates satisfy y=0 with slack inequalities. At the restart
    # the objective rises by only 7.2e-11, but the free x derivative is 2.4e-4.
    functions = _CollocationFunctions(
        objective=lambda x: 1.0 + 200 * x[0] ** 2,
        gradient=lambda x: np.array([400 * x[0], 0.0]),
        equalities=lambda x: x[1:],
        equality_jacobian=lambda x: np.array([[0.0, 1.0]]),
        training=lambda x: np.ones(1),
        training_jacobian=lambda x: np.zeros((1, 2)),
        path=lambda x: np.ones(1),
        path_jacobian=lambda x: np.zeros((1, 2)),
    )
    x = np.array([6e-7, 0.0])
    incumbent = OptimizeResult(success=True, fun=1.0, x=np.zeros(2))
    restart = OptimizeResult(success=True, fun=functions.objective(x), x=x)
    assert not _prefer_slsqp_restart(incumbent, restart, functions, -np.ones(2), np.ones(2), 1e-7)


def test_pilot_moments_integrate_partial_intervals(coarse_solution) -> None:
    for intervals in (8, 24):
        time = np.linspace(0, 70, intervals + 1)
        # A unit wage gives earnings and hours the same linear path.
        path = replace(
            coarse_solution,
            time=time,
            hours=0.1 + 0.01 * time,
            human_capital=np.ones_like(time),
            investment_share=np.zeros_like(time),
        )
        assert pilot_moments(path) == pytest.approx(
            {
                "earnings_growth": np.log(0.325 / 0.225),
                "mean_hours": 0.4,
            }
        )


def test_multistart_compares_distinct_accepted_paths_in_economic_units() -> None:
    trial = solve_lifecycle_multistart(benchmark_params(human_capital_productivity=0.209))
    low, high = trial.candidates
    for candidate in trial.candidates:
        assert candidate.diagnostics.accepted_success, candidate.diagnostics.failed_checks
        assert np.isfinite(candidate.diagnostics.independent_asset_error)
        path = candidate.path
        np.testing.assert_array_equal(path.optimizer_result.x, path.decision)
        assert path.optimizer_result.fun == pytest.approx(
            -path.lifetime_utility / path.params.horizon
        )
    assert trial.best_accepted is low
    assert low.path.lifetime_utility - high.path.lifetime_utility > 0.3
    assert pilot_moments(low.path)["mean_hours"] < 0.1
    assert pilot_moments(high.path)["mean_hours"] > 0.4

    rejected = replace(low, diagnostics=replace(low.diagnostics, accepted_success=False))
    assert MultistartResult((rejected, high)).best_accepted is high
    assert MultistartResult((rejected,)).best_accepted is None


def test_market_work_windows_count_paid_training_and_keep_zero_hours(coarse_solution) -> None:
    time = np.array([0, 10, 15, 20, 25, 30, 35, 40, 45])
    path = replace(
        coarse_solution,
        time=time,
        hours=np.array([0, 0.2, 0.2, 0.4, 0.4, 0.8, 0.8, 0, 0.2]),
        human_capital=np.ones(time.size),
        investment_share=np.array([1, 0.5, 0.5, 0.5, 0.5, 1, 1, 0, 0.5]),
    )
    assert pilot_moments(path, market_work=True) == pytest.approx(
        {"earnings_growth": np.log(2), "mean_hours": 0.15}
    )
    assert pilot_moments(path)["mean_hours"] == pytest.approx(0.55)
    assert late_mean_hours(path) == pytest.approx(0.1)


def test_prediction_keeps_utility_winner_and_reports_failures(coarse_solution, monkeypatch) -> None:
    params = benchmark_params(human_capital_productivity=0.209)
    path = replace(coarse_solution, params=params)
    checks = diagnose_path(coarse_solution, independent_integration=False)
    winner = PathCandidate("first", path, checks)
    duplicate = replace(winner, start="another guess")
    rejected = PathCandidate(
        "rejected",
        replace(path, lifetime_utility=100.0),
        replace(checks, accepted_success=False, failed_checks={"optimizer_success": False}),
    )

    def set_candidates(*candidates):
        monkeypatch.setattr(
            identification, "_reference_trial", lambda: MultistartResult(candidates)
        )

    set_candidates(winner, duplicate, rejected)
    fit_only = predict_pilot_moments(0.209, 1)
    with_holdout = predict_pilot_moments(0.209, 1, include_holdout=True)
    assert fit_only.failure is None and with_holdout.failure is None
    assert fit_only.selected is with_holdout.selected is winner
    assert with_holdout.fit == fit_only.fit
    assert fit_only.holdout == {} and with_holdout.holdout.keys() == {"late_mean_hours"}
    assert with_holdout.units == {
        "earnings_growth": "log_points",
        "mean_hours": "time_share",
        "late_mean_hours": "time_share",
    }
    assert fit_only.distinct_utility_gap is None
    assert fit_only.candidates[1].fit_minus_selected == {"earnings_growth": 0, "mean_hours": 0}
    assert fit_only.candidates[2].candidate.diagnostics.failed_checks == {
        "optimizer_success": False
    }

    set_candidates(rejected)
    failed = predict_pilot_moments(0.209, 1)
    assert failed.failure == "No accepted path" and not failed.fit and failed.selected is None

    # Zero earnings at the utility winner cannot promote the runner-up.
    unmeasurable = replace(winner, path=replace(path, lifetime_utility=1, hours=path.hours * 0))
    set_candidates(unmeasurable, duplicate)
    failed = predict_pilot_moments(0.209, 1)
    assert failed.selected is unmeasurable and not failed.fit
    assert failed.failure and "positive mean earnings" in failed.failure
    assert failed.distinct_utility_gap == pytest.approx(1 - path.lifetime_utility)

    truncated = replace(winner, path=replace(path, time=np.linspace(0, 40, path.time.size)))
    set_candidates(truncated)
    assert predict_pilot_moments(0.209, 1).failure is None
    assert "Missing model years" in str(
        predict_pilot_moments(0.209, 1, include_holdout=True).failure
    )
