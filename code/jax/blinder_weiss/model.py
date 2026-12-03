"""Economic primitives for the Blinder--Weiss lifecycle problem.

The implementation uses labor hours ``h`` throughout. Leisure is ``1 - h``.
The terminal bequest is discounted by ``exp(-rho * T)`` in the objective.
"""

from __future__ import annotations

from math import sqrt
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array


class ModelParams(NamedTuple):
    """Parameters and initial conditions for one deterministic lifecycle."""

    horizon: float = 70.0
    rho: float = 0.03
    interest_rate: float = 0.05
    human_capital_depreciation: float = 0.05
    human_capital_productivity: float = 0.22
    consumption_power: float = -1.0
    consumption_weight: float = 1.0
    leisure_power: float = -1.0
    leisure_weight: float = 1.0
    bequest_power: float = -1.0
    bequest_weight: float = 1.0
    initial_assets: float = 5.0
    initial_human_capital: float = 1.0
    asset_floor: float = 0.0
    training_pay_adjustment: float = 0.0


def validate_training_pay_adjustment(adjustment: float) -> None:
    """Keep the quadratic strictly concave with negative endpoint slopes."""
    curvature = (sqrt(1.25) - 0.5) ** 2 + adjustment
    if not 0 < curvature < 1:
        raise ValueError(
            "Training pay adjustment requires 0 < (sqrt(1.25) - 0.5)^2 + adjustment < 1"
        )


def benchmark_params(**overrides: float) -> ModelParams:
    """Return the documented benchmark, optionally replacing named fields."""

    params = ModelParams()
    unknown = set(overrides).difference(params._fields)
    if unknown:
        names = ", ".join(sorted(unknown))
        raise TypeError(f"Unknown model parameter(s): {names}")
    return params._replace(**overrides)


def power_utility(quantity: Array, power: float) -> Array:
    """Power utility in the parameterization used by the legacy notebooks."""

    return jnp.power(quantity, power) / power


def marginal_power_utility(quantity: Array, power: float) -> Array:
    """Derivative of :func:`power_utility` with respect to quantity."""

    return jnp.power(quantity, power - 1.0)


def earnings_tradeoff(
    investment_share: Array,
    adjustment: float = 0.0,
) -> Array:
    """Legacy job-earnings tradeoff plus ``adjustment * x * (1 - x)``.

    It satisfies ``g(0) = 1``, ``g(1) = 0``, and has finite negative
    derivatives at both endpoints. Bounds on ``x`` are imposed by the NLP;
    clipping here would introduce unnecessary nondifferentiabilities.
    """

    slope = jnp.sqrt(1.25) - 0.5
    baseline = 1.25 - jnp.square(slope * investment_share + 0.5)
    return baseline + adjustment * investment_share * (1.0 - investment_share)


def earnings_tradeoff_prime(
    investment_share: Array,
    adjustment: float = 0.0,
) -> Array:
    """Analytic derivative of :func:`earnings_tradeoff`."""

    slope = jnp.sqrt(1.25) - 0.5
    return -2.0 * slope * (slope * investment_share + 0.5) + adjustment * (
        1.0 - 2 * investment_share
    )


def effective_earnings_share(hours: Array, training_time: Array, adjustment: float = 0.0) -> Array:
    """Return ``h * g(q / h)`` with a finite value at zero hours.

    ``q = h * x`` is time spent accumulating human capital. The quadratic
    benchmark tradeoff has ``g(x) = 1 - b*x - b**2*x**2``, so its perspective
    is continuous at retirement ``(h, q) = (0, 0)``. The NLP imposes
    ``0 <= q <= h``.
    """

    slope = jnp.sqrt(1.25) - 0.5
    safe_hours = jnp.where(hours > 0.0, hours, 1.0)
    return (
        hours
        - (slope - adjustment) * training_time
        - (jnp.square(slope) + adjustment) * jnp.square(training_time) / safe_hours
    )


def flow_utility(
    consumption: Array,
    hours: Array,
    params: ModelParams,
) -> Array:
    """Instantaneous utility from consumption and leisure."""

    leisure = 1.0 - hours
    return params.consumption_weight * power_utility(
        consumption, params.consumption_power
    ) + params.leisure_weight * power_utility(leisure, params.leisure_power)


def bequest_utility(terminal_assets: Array, params: ModelParams) -> Array:
    """Undiscounted terminal bequest utility."""

    return params.bequest_weight * power_utility(terminal_assets, params.bequest_power)


def dynamics(
    state: Array,
    control: Array,
    params: ModelParams,
) -> Array:
    """Dynamics in assets and log human capital.

    ``state = [A, log(K)]`` and ``control = [c, h, q]``, where ``q = h*x`` is
    training time. Using ``log(K)`` enforces positive human capital and removes
    multiplicative growth from the second state equation.
    """

    assets, log_human_capital = state
    consumption, hours, training_time = control
    human_capital = jnp.exp(log_human_capital)
    # SLSQP may evaluate q > h, even when both are within roundoff of zero.
    # Use the tangent at q=h there: g(1)=0, so it equals (q-h)*g'(1).
    # Mask the quadratic's input too, so autodiff never forms (q/h)^2
    # on that branch. On the feasible cone the original perspective applies.
    above_hours = training_time > hours
    earnings_share = jnp.where(
        above_hours,
        (training_time - hours)
        * earnings_tradeoff_prime(jnp.asarray(1.0), params.training_pay_adjustment),
        effective_earnings_share(
            hours, jnp.where(above_hours, 0.0, training_time), params.training_pay_adjustment
        ),
    )
    earnings = earnings_share * human_capital
    asset_growth = params.interest_rate * assets + earnings - consumption
    log_human_capital_growth = (
        params.human_capital_productivity * training_time - params.human_capital_depreciation
    )
    return jnp.stack((asset_growth, log_human_capital_growth))


batched_dynamics = jax.vmap(dynamics, in_axes=(0, 0, None))
