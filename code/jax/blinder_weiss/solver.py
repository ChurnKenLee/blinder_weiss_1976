"""SciPy constrained optimization driven by JAX derivatives."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import pairwise
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from cyipopt import minimize_ipopt
from scipy.optimize import Bounds, NonlinearConstraint, OptimizeResult, lsq_linear, minimize
from scipy.sparse import coo_array

from .model import (
    ModelParams,
    benchmark_params,
    earnings_tradeoff,
    validate_training_pay_adjustment,
)
from .transcription import (
    CollocationScheme,
    DecisionLayout,
    asset_path_slack,
    decision_bounds,
    equality_constraints,
    interpolate_decision,
    lifetime_utility,
    make_initial_guess,
    scaled_negative_objective,
    training_time_slack,
)


@dataclass(frozen=True)
class SolverConfig:
    """Numerical settings for one direct-collocation solve."""

    intervals: int = 24
    scheme: CollocationScheme = "hermite-simpson"
    optimizer: str = "SLSQP"
    max_iterations: int = 2_000
    slsqp_restarts: int = 1
    objective_tolerance: float = 1e-11
    constraint_tolerance: float = 1e-7
    consumption_floor: float = 1e-8
    leisure_floor: float = 1e-8
    terminal_asset_floor: float = 1e-8
    display: bool = False
    scale_slsqp_variables: bool = False


@dataclass(frozen=True)
class CollocationResult:
    """Economic paths and solver metadata from one mesh."""

    params: ModelParams
    config: SolverConfig
    time: np.ndarray
    decision: np.ndarray
    assets: np.ndarray
    log_human_capital: np.ndarray
    human_capital: np.ndarray
    consumption: np.ndarray
    hours: np.ndarray
    training_time: np.ndarray
    investment_share: np.ndarray
    lifetime_utility: float
    max_constraint_violation: float
    success: bool
    optimizer_success: bool
    status: int
    message: str
    iterations: int
    optimizer_result: OptimizeResult

    @property
    def leisure(self) -> np.ndarray:
        return 1.0 - self.hours

    @property
    def wage(self) -> np.ndarray:
        tradeoff = np.asarray(
            earnings_tradeoff(
                jnp.asarray(self.investment_share), self.params.training_pay_adjustment
            )
        )
        return tradeoff * self.human_capital

    @property
    def labor_earnings(self) -> np.ndarray:
        return self.hours * np.asarray(self.wage)


def _validate_inputs(params: ModelParams, config: SolverConfig) -> None:
    validate_training_pay_adjustment(params.training_pay_adjustment)
    if config.intervals < 2:
        raise ValueError("At least two collocation intervals are required")
    if config.scheme not in ("trapezoid", "hermite-simpson"):
        raise ValueError(f"Unknown collocation scheme: {config.scheme}")
    if config.optimizer not in ("ipopt", "SLSQP", "trust-constr"):
        raise ValueError("optimizer must be 'ipopt', 'SLSQP', or 'trust-constr'")
    if config.slsqp_restarts < 0:
        raise ValueError("slsqp_restarts cannot be negative")
    if params.horizon <= 0.0:
        raise ValueError("horizon must be positive")
    if params.initial_human_capital <= 0.0:
        raise ValueError("initial_human_capital must be positive")
    if params.initial_assets < params.asset_floor:
        raise ValueError("initial_assets cannot be below asset_floor")
    for name in ("consumption_power", "leisure_power", "bequest_power"):
        if getattr(params, name) == 0.0:
            raise ValueError(f"{name} cannot be zero; use a small nonzero value")


KKT_TOLERANCE = 1e-4


class _CollocationFunctions(NamedTuple):
    objective: Callable[[np.ndarray], float]
    gradient: Callable[[np.ndarray], np.ndarray]
    equalities: Callable[[np.ndarray], np.ndarray]
    equality_jacobian: Callable[[np.ndarray], np.ndarray]
    training: Callable[[np.ndarray], np.ndarray]
    training_jacobian: Callable[[np.ndarray], np.ndarray]
    path: Callable[[np.ndarray], np.ndarray]
    path_jacobian: Callable[[np.ndarray], np.ndarray]

    def max_violation(self, x: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
        return float(
            np.max(
                [
                    np.max(np.abs(self.equalities(x))),
                    -np.min(self.training(x)),
                    -np.min(self.path(x)),
                    np.max(lower - x),
                    np.max(x - upper),
                ]
            )
        )

    def kkt_residual(
        self, x: np.ndarray, lower: np.ndarray, upper: np.ndarray, multipliers: np.ndarray | None
    ) -> float:
        # SciPy orders the rows as equalities, h-q, then midpoint assets.
        gradient = self.gradient(x)
        equality = self.equality_jacobian(x)
        inequality = np.vstack((self.training_jacobian(x), self.path_jacobian(x)))
        slack = np.concatenate((self.training(x), self.path(x)))
        active_tolerance = 1e-6
        at_lower = x <= lower + active_tolerance
        at_upper = x >= upper - active_tolerance

        def residual(eq_dual: np.ndarray, ineq_dual: np.ndarray) -> float:
            lag = gradient - equality.T @ eq_dual - inequality.T @ ineq_dual
            # For minimization the derivative may be positive at a lower bound
            # and negative at an upper bound. Recover the implied box duals.
            lower_dual = np.where(at_lower, np.maximum(lag, 0.0), 0.0)
            upper_dual = np.where(at_upper, np.maximum(-lag, 0.0), 0.0)
            return float(
                np.max(
                    [
                        np.max(np.abs(lag - lower_dual + upper_dual)),
                        -np.min(ineq_dual),
                        np.max(np.abs(ineq_dual * slack)),
                        np.max(np.abs(lower_dual[at_lower] * (x - lower)[at_lower]), initial=0.0),
                        np.max(np.abs(upper_dual[at_upper] * (upper - x)[at_upper]), initial=0.0),
                    ]
                )
            )

        supplied = np.inf
        if multipliers is not None and np.shape(multipliers) == (len(equality) + len(slack),):
            supplied = residual(multipliers[: len(equality)], multipliers[len(equality) :])
            if supplied <= KKT_TOLERANCE:
                return supplied

        # A QP multiplier can be stale at the returned NLP decision. Fit
        # nonnegative multipliers on *all* active inequalities and box bounds.
        # At retirement, h=q=0 activates three dependent normals at once.
        active = slack <= active_tolerance
        identity = np.eye(len(x))
        normals = np.vstack((equality, inequality[active], identity[at_lower], -identity[at_upper]))
        if not np.isfinite(normals).all() or not np.isfinite(gradient).all():
            return np.inf
        dual_lower = np.zeros(len(normals))
        dual_lower[: len(equality)] = -np.inf
        fit = lsq_linear(normals.T, gradient, bounds=(dual_lower, np.inf), method="bvls", tol=1e-12)
        ineq_dual = np.zeros(len(slack))
        ineq_dual[active] = fit.x[len(equality) : len(equality) + np.count_nonzero(active)]
        rebuilt = residual(fit.x[: len(equality)], ineq_dual)
        return float(np.fmin(supplied, rebuilt))


def _prefer_slsqp_restart(
    incumbent: OptimizeResult,
    restart: OptimizeResult,
    functions: _CollocationFunctions,
    lower: np.ndarray,
    upper: np.ndarray,
    constraint_tolerance: float,
) -> bool:
    if not (restart.success and restart.fun <= incumbent.fun + 1e-10):
        return False
    if not functions.max_violation(restart.x, lower, upper) <= constraint_tolerance:
        return False
    if not functions.max_violation(incumbent.x, lower, upper) <= constraint_tolerance:
        return True

    def stationarity(candidate: OptimizeResult) -> float:
        return functions.kkt_residual(
            candidate.x, lower, upper, getattr(candidate, "multipliers", None)
        )

    # An objective improvement may trade some stationarity within tolerance.
    # A near tie with no improvement must preserve or improve both measures.
    limit = stationarity(incumbent)
    if restart.fun < incumbent.fun:
        limit = max(KKT_TOLERANCE, limit)
    return stationarity(restart) <= limit


# Reuse the most recent compiled derivatives when diagnose_path follows a solve.
@lru_cache(maxsize=1)
def _jax_scipy_functions(params: ModelParams, config: SolverConfig) -> _CollocationFunctions:
    objective_jax = jax.jit(
        lambda decision: scaled_negative_objective(
            decision,
            params,
            config.intervals,
            config.scheme,
        )
    )
    gradient_jax = jax.jit(jax.grad(objective_jax))
    constraints_jax = jax.jit(
        lambda decision: equality_constraints(decision, params, config.intervals, config.scheme)
    )
    constraint_jacobian_jax = jax.jit(jax.jacrev(constraints_jax))
    training_slack_jax = jax.jit(lambda decision: training_time_slack(decision, config.intervals))
    training_slack_jacobian_jax = jax.jit(jax.jacrev(training_slack_jax))
    path_slack_jax = jax.jit(
        lambda decision: asset_path_slack(
            decision,
            params,
            config.intervals,
            config.scheme,
        )
    )
    path_slack_jacobian_jax = jax.jit(jax.jacrev(path_slack_jax))

    def objective_np(decision: np.ndarray) -> float:
        return float(objective_jax(jnp.asarray(decision)))

    def gradient_np(decision: np.ndarray) -> np.ndarray:
        return np.asarray(gradient_jax(jnp.asarray(decision)), dtype=np.float64)

    def constraints_np(decision: np.ndarray) -> np.ndarray:
        return np.asarray(constraints_jax(jnp.asarray(decision)), dtype=np.float64)

    def constraint_jacobian_np(decision: np.ndarray) -> np.ndarray:
        return np.asarray(constraint_jacobian_jax(jnp.asarray(decision)), dtype=np.float64)

    def training_slack_np(decision: np.ndarray) -> np.ndarray:
        return np.asarray(training_slack_jax(jnp.asarray(decision)), dtype=np.float64)

    def training_slack_jacobian_np(decision: np.ndarray) -> np.ndarray:
        return np.asarray(training_slack_jacobian_jax(jnp.asarray(decision)), dtype=np.float64)

    def path_slack_np(decision: np.ndarray) -> np.ndarray:
        return np.asarray(path_slack_jax(jnp.asarray(decision)), dtype=np.float64)

    def path_slack_jacobian_np(decision: np.ndarray) -> np.ndarray:
        return np.asarray(path_slack_jacobian_jax(jnp.asarray(decision)), dtype=np.float64)

    return _CollocationFunctions(
        objective_np,
        gradient_np,
        constraints_np,
        constraint_jacobian_np,
        training_slack_np,
        training_slack_jacobian_np,
        path_slack_np,
        path_slack_jacobian_np,
    )


def _constraint_sparsity(intervals: int) -> tuple[np.ndarray, np.ndarray]:
    """Conservative local sparsity pattern for the collocation Jacobian."""

    layout = DecisionLayout(intervals)
    rows = [0, 1]
    columns = [0, 1]
    for interval in range(intervals):
        state_columns = [
            2 * interval,
            2 * interval + 1,
            2 * (interval + 1),
            2 * (interval + 1) + 1,
        ]
        control_offset = layout.state_size
        control_columns = [
            control_offset + 3 * node + control
            for node in (interval, interval + 1)
            for control in range(3)
        ]
        local_columns = state_columns + control_columns
        for equation in range(2):
            row = 2 + 2 * interval + equation
            rows.extend([row] * len(local_columns))
            columns.extend(local_columns)
    return np.asarray(rows, dtype=np.int32), np.asarray(columns, dtype=np.int32)


def _path_constraint_sparsity(intervals: int) -> tuple[np.ndarray, np.ndarray]:
    """Conservative local sparsity pattern for midpoint asset constraints."""

    layout = DecisionLayout(intervals)
    rows: list[int] = []
    columns: list[int] = []
    for interval in range(intervals):
        state_columns = [
            2 * interval,
            2 * interval + 1,
            2 * (interval + 1),
            2 * (interval + 1) + 1,
        ]
        control_columns = [
            layout.state_size + 3 * node + control
            for node in (interval, interval + 1)
            for control in range(3)
        ]
        local_columns = state_columns + control_columns
        rows.extend([interval] * len(local_columns))
        columns.extend(local_columns)
    return np.asarray(rows, dtype=np.int32), np.asarray(columns, dtype=np.int32)


def _slsqp_runner(
    functions: _CollocationFunctions,
    params: ModelParams,
    config: SolverConfig,
    bounds: Bounds,
) -> Callable[[np.ndarray], OptimizeResult]:
    """Build SLSQP callbacks and return candidates in the original NLP units."""
    scale = None
    solver_bounds = bounds
    if config.scale_slsqp_variables:
        # Each node's weight in the mean-utility objective is O(1/N).
        # z=x/scale offsets this loss of curvature in SLSQP's initial unit metric.
        layout = DecisionLayout(config.intervals)
        wealth_unit = max(1.0, abs(params.initial_assets), params.initial_human_capital)
        consumption_unit = max(
            1.0, params.initial_human_capital, abs(params.interest_rate * params.initial_assets)
        )
        scale = np.sqrt(config.intervals) * layout.pack(
            np.tile([wealth_unit, 1.0], (layout.nodes, 1)),
            np.tile([consumption_unit, 1.0, 1.0], (layout.nodes, 1)),
        )
        solver_bounds = Bounds(bounds.lb / scale, bounds.ub / scale)  # pyright: ignore[reportArgumentType]

    def value[T](fn: Callable[[np.ndarray], T]) -> Callable[[np.ndarray], T]:
        if scale is None:
            return fn
        return lambda z: fn(z * scale)

    def derivative(fn: Callable[[np.ndarray], np.ndarray]) -> Callable[[np.ndarray], np.ndarray]:
        if scale is None:
            return fn
        return lambda z: fn(z * scale) * scale

    constraints = [
        {"type": kind, "fun": value(fun), "jac": derivative(jac)}
        for kind, fun, jac in (
            ("eq", functions.equalities, functions.equality_jacobian),
            ("ineq", functions.training, functions.training_jacobian),
            ("ineq", functions.path, functions.path_jacobian),
        )
    ]

    def run(start: np.ndarray) -> OptimizeResult:
        result = minimize(
            value(functions.objective),
            start if scale is None else start / scale,
            method="SLSQP",
            jac=derivative(functions.gradient),
            bounds=solver_bounds,
            constraints=constraints,
            options={
                "disp": config.display,
                "ftol": config.objective_tolerance,
                "maxiter": config.max_iterations,
            },
        )
        if scale is not None:
            result.x = result.x * scale
            # At retirement roundoff may select an arbitrary q/h derivative.
            # Return the exact feasible vertex for pairs within machine noise
            # of zero. Reevaluate this actual decision before restart selection
            # and subsequent feasibility, KKT and independent integration checks.
            _, controls = layout.unpack(result.x)
            time_controls = controls[:, 1:]
            retired = np.all(np.abs(time_controls) <= 32 * np.finfo(np.float64).eps, axis=1)
            time_controls[retired] = 0.0
            result.fun = functions.objective(result.x)
            result.jac = functions.gradient(result.x)
        return result

    return run


def solve_lifecycle(
    params: ModelParams | None = None,
    config: SolverConfig | None = None,
    *,
    initial_decision: np.ndarray | None = None,
) -> CollocationResult:
    """Solve one deterministic lifecycle path by direct collocation."""

    params = benchmark_params() if params is None else params
    config = SolverConfig() if config is None else config
    _validate_inputs(params, config)
    layout = DecisionLayout(config.intervals)

    if initial_decision is None:
        initial_decision = make_initial_guess(params, config.intervals)
    initial_decision = np.asarray(initial_decision, dtype=np.float64)
    if initial_decision.shape != (layout.size,):
        raise ValueError(
            f"initial_decision must have shape {(layout.size,)}, got {initial_decision.shape}"
        )

    lower, upper = decision_bounds(
        params,
        config.intervals,
        consumption_floor=config.consumption_floor,
        leisure_floor=config.leisure_floor,
        terminal_asset_floor=config.terminal_asset_floor,
    )
    initial_decision = np.clip(initial_decision, lower, upper)
    functions = _jax_scipy_functions(params, config)
    (
        objective_np,
        gradient_np,
        constraints_np,
        constraint_jacobian_np,
        training_slack_np,
        training_slack_jacobian_np,
        path_slack_np,
        path_slack_jacobian_np,
    ) = functions

    sparsity_rows, sparsity_columns = _constraint_sparsity(config.intervals)
    path_rows, path_columns = _path_constraint_sparsity(config.intervals)

    def constraint_jacobian_sparse_np(decision: np.ndarray) -> coo_array:
        dense_jacobian = constraint_jacobian_np(decision)
        values = dense_jacobian[sparsity_rows, sparsity_columns]
        return coo_array(
            (values, (sparsity_rows, sparsity_columns)),
            shape=dense_jacobian.shape,
        )

    training_rows = np.arange(layout.nodes, dtype=np.int32)
    training_hours_columns = layout.state_size + 3 * training_rows + 1
    training_time_columns = layout.state_size + 3 * training_rows + 2
    training_columns = np.concatenate((training_hours_columns, training_time_columns))
    repeated_training_rows = np.concatenate((training_rows, training_rows))

    def training_slack_jacobian_sparse_np(decision: np.ndarray) -> coo_array:
        dense_jacobian = training_slack_jacobian_np(decision)
        values = dense_jacobian[repeated_training_rows, training_columns]
        return coo_array(
            (values, (repeated_training_rows, training_columns)),
            shape=dense_jacobian.shape,
        )

    def path_slack_jacobian_sparse_np(decision: np.ndarray) -> coo_array:
        dense_jacobian = path_slack_jacobian_np(decision)
        values = dense_jacobian[path_rows, path_columns]
        return coo_array(
            (values, (path_rows, path_columns)),
            shape=dense_jacobian.shape,
        )

    # Trigger compilation outside SciPy so compilation time is not confused
    # with a slow optimizer evaluation in notebook diagnostics.
    objective_np(initial_decision)
    gradient_np(initial_decision)
    constraints_np(initial_decision)
    constraint_jacobian_np(initial_decision)
    training_slack_np(initial_decision)
    training_slack_jacobian_np(initial_decision)
    path_slack_np(initial_decision)
    path_slack_jacobian_np(initial_decision)
    # SciPy accepts array-like bounds; its untyped source is inferred too narrowly
    # by basedpyright because the constructor defaults are scalar infinities.
    variable_bounds = Bounds(lower, upper)  # pyright: ignore[reportArgumentType]

    if config.optimizer == "ipopt":
        constraints: Any = [
            {
                "type": "eq",
                "fun": constraints_np,
                "jac": constraint_jacobian_sparse_np,
            },
            {
                "type": "ineq",
                "fun": training_slack_np,
                "jac": training_slack_jacobian_sparse_np,
            },
            {
                "type": "ineq",
                "fun": path_slack_np,
                "jac": path_slack_jacobian_sparse_np,
            },
        ]
        optimizer_result = minimize_ipopt(
            objective_np,
            initial_decision,
            jac=gradient_np,
            bounds=variable_bounds,
            constraints=constraints,
            tol=config.objective_tolerance,
            options={
                "acceptable_constr_viol_tol": config.constraint_tolerance,
                "acceptable_tol": max(config.objective_tolerance, 1e-8),
                "bound_relax_factor": 0.0,
                "disp": config.display,
                "hessian_approximation": "limited-memory",
                "honor_original_bounds": "yes",
                "maxiter": config.max_iterations,
                "mu_strategy": "adaptive",
            },
        )
    elif config.optimizer == "SLSQP":
        run_slsqp = _slsqp_runner(functions, params, config, variable_bounds)
        optimizer_result = run_slsqp(initial_decision)
        total_iterations = int(getattr(optimizer_result, "nit", 0))
        # SLSQP can terminate on a tiny objective change while its BFGS model
        # still gives poor stationarity at a newly active path constraint. A
        # restart resets that model and is an inexpensive, effective polish.
        for _ in range(config.slsqp_restarts):
            if not optimizer_result.success:
                break
            restart_result = run_slsqp(np.asarray(optimizer_result.x))
            total_iterations += int(getattr(restart_result, "nit", 0))
            if not _prefer_slsqp_restart(
                optimizer_result,
                restart_result,
                functions,
                lower,
                upper,
                config.constraint_tolerance,
            ):
                break
            optimizer_result = restart_result
        optimizer_result.nit = total_iterations
    else:
        # SciPy accepts callable Jacobians. Its untyped constructor's string
        # default alone is inferred by basedpyright.
        constraints = [
            NonlinearConstraint(
                constraints_np,
                lb=0.0,
                ub=0.0,
                jac=constraint_jacobian_np,  # pyright: ignore[reportArgumentType]
            ),
            NonlinearConstraint(
                training_slack_np,
                lb=0.0,
                ub=np.inf,
                jac=training_slack_jacobian_np,  # pyright: ignore[reportArgumentType]
            ),
            NonlinearConstraint(
                path_slack_np,
                lb=0.0,
                ub=np.inf,
                jac=path_slack_jacobian_np,  # pyright: ignore[reportArgumentType]
            ),
        ]
        options = {
            "barrier_tol": config.objective_tolerance,
            "disp": config.display,
            "gtol": config.objective_tolerance,
            "maxiter": config.max_iterations,
            "xtol": config.objective_tolerance,
        }

        optimizer_result = minimize(
            objective_np,
            initial_decision,
            method=config.optimizer,
            jac=gradient_np,
            bounds=variable_bounds,
            constraints=constraints,
            options=options,
        )

    decision = np.asarray(optimizer_result.x, dtype=np.float64)
    states_jax, controls_jax = layout.unpack(jnp.asarray(decision))
    states = np.asarray(states_jax)
    controls = np.asarray(controls_jax)
    max_constraint_violation = functions.max_violation(decision, lower, upper)
    optimizer_success = bool(optimizer_result.success)
    success = optimizer_success and max_constraint_violation <= config.constraint_tolerance
    utility = float(
        lifetime_utility(jnp.asarray(decision), params, config.intervals, config.scheme)
    )

    training_time = controls[:, 2]
    investment_share = np.divide(
        training_time,
        controls[:, 1],
        out=np.zeros_like(training_time),
        where=controls[:, 1] > 1e-10,
    )
    investment_share = np.clip(investment_share, 0.0, 1.0)

    raw_message = optimizer_result.message
    message = (
        raw_message.decode("utf-8", errors="replace")
        if isinstance(raw_message, bytes)
        else str(raw_message)
    )

    return CollocationResult(
        params=params,
        config=config,
        time=np.linspace(0.0, params.horizon, layout.nodes),
        decision=decision,
        assets=states[:, 0],
        log_human_capital=states[:, 1],
        human_capital=np.exp(states[:, 1]),
        consumption=controls[:, 0],
        hours=controls[:, 1],
        training_time=training_time,
        investment_share=investment_share,
        lifetime_utility=utility,
        max_constraint_violation=max_constraint_violation,
        success=success,
        optimizer_success=optimizer_success,
        status=int(optimizer_result.status),
        message=message,
        iterations=int(getattr(optimizer_result, "nit", -1)),
        optimizer_result=optimizer_result,
    )


def solve_mesh_sequence(
    intervals: tuple[int, ...] | list[int],
    params: ModelParams | None = None,
    config: SolverConfig | None = None,
) -> list[CollocationResult]:
    """Solve coarse-to-fine meshes, interpolating each path as the next start."""

    if not intervals:
        raise ValueError("intervals cannot be empty")
    if any(next_n <= current_n for current_n, next_n in pairwise(intervals)):
        raise ValueError("intervals must be strictly increasing")

    params = benchmark_params() if params is None else params
    base_config = SolverConfig() if config is None else config
    results: list[CollocationResult] = []
    warm_start: np.ndarray | None = None
    old_intervals: int | None = None

    for mesh_intervals in intervals:
        mesh_config = replace(base_config, intervals=mesh_intervals)
        if warm_start is not None and old_intervals is not None:
            warm_start = interpolate_decision(
                warm_start, old_intervals, mesh_intervals, params.horizon
            )
        result = solve_lifecycle(params, mesh_config, initial_decision=warm_start)
        results.append(result)
        warm_start = result.decision
        old_intervals = mesh_intervals

    return results
