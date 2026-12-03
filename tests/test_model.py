from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from blinder_weiss.model import (
    benchmark_params,
    dynamics,
    earnings_tradeoff,
    earnings_tradeoff_prime,
    effective_earnings_share,
)


def test_benchmark_has_normal_lifecycle_discount_condition() -> None:
    params = benchmark_params()
    assert params.rho < params.interest_rate + params.human_capital_depreciation
    assert params.initial_assets > params.asset_floor
    assert params.human_capital_productivity == pytest.approx(0.22)


@pytest.mark.parametrize("adjustment", [-0.25, 0.0, 0.25])
def test_earnings_tradeoff_has_required_endpoints_and_concavity(adjustment) -> None:
    assert float(earnings_tradeoff(jnp.asarray(0.0), adjustment)) == pytest.approx(1.0)
    assert float(earnings_tradeoff(jnp.asarray(1.0), adjustment)) == pytest.approx(0.0, abs=1e-14)
    for x in (0.0, 0.5, 1.0):
        derivative = jax.grad(earnings_tradeoff)(x, adjustment)
        assert derivative == pytest.approx(earnings_tradeoff_prime(x, adjustment))
        assert derivative < 0
    second_derivative = jax.grad(jax.grad(earnings_tradeoff))(jnp.asarray(0.5), adjustment)
    assert float(second_derivative) < 0.0


@pytest.mark.parametrize("adjustment", [-0.25, 0.0, 0.25])
def test_training_time_perspective_matches_original_controls(adjustment) -> None:
    hours = jnp.asarray([0.2, 0.5, 0.9])
    investment_share = jnp.asarray([0.0, 0.4, 1.0])
    training_time = hours * investment_share
    expected = hours * earnings_tradeoff(investment_share, adjustment)
    np.testing.assert_allclose(
        effective_earnings_share(hours, training_time, adjustment), expected, rtol=1e-13, atol=1e-13
    )
    assert float(effective_earnings_share(jnp.asarray(0.0), jnp.asarray(0.0), adjustment)) == 0.0


def test_training_pay_changes_asset_growth_on_both_sides_of_full_training() -> None:
    state = jnp.array([0.0, 0.0])
    params = benchmark_params(training_pay_adjustment=0.25)
    for training in (0.25, 0.5, 0.51):
        control = jnp.array([1.0, 0.5, training])
        earnings = dynamics(state, control, params)[0] + 1
        if training <= 0.5:
            expected = 0.5 * earnings_tradeoff(training / 0.5, 0.25)
        else:
            expected = (training - 0.5) * earnings_tradeoff_prime(1.0, 0.25)
        assert earnings == pytest.approx(expected)


def test_log_human_capital_dynamics_use_training_time() -> None:
    params = benchmark_params()
    state = jnp.asarray([params.initial_assets, jnp.log(params.initial_human_capital)])
    control = jnp.asarray([1.0, 0.6, 0.3])
    state_growth = dynamics(state, control, params)
    expected_log_growth = (
        params.human_capital_productivity * control[2] - params.human_capital_depreciation
    )
    assert float(state_growth[1]) == pytest.approx(float(expected_log_growth))
