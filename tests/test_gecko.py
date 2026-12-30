"""
Tests for geope/gecko.py.

Covers the Gecko null-space post-processor, which moves parameters within the
Jacobian null space to improve a secondary objective while preserving fidelity.

Tested items:
  Functions (geope.gecko):
    - find_row_space
    - _orthonormal_range
    - _row_space_gradient_step
  Classes:
    - Gecko (including ``optimize`` over weighted sums of objectives)

The objectives' costs themselves are covered in ``test_objectives.py``.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from geope.gecko import (
    Gecko,
    _orthonormal_range,
    _row_space_gradient_step,
    find_row_space,
)
from geope.geope import Geope
from geope.grape import Grape
from geope.objectives import (
    BoundViolation,
    CustomObjective,
    PeakAmplitude,
    PulseLength,
    Smoothness,
    as_weighted_sum,
    resolve_bounds,
)
from geope.optimizers import Adam
from geope.parameters import Parameters
from geope.utils import (
    construct_full_pauli_basis,
    construct_Heisenberg_pauli_basis,
    construct_restricted_pauli_basis,
)


def _params_2q(
    cnot,
    full_basis_2q,
    projected_basis_2q,
    *,
    drift_basis=None,
    drift_values=None,
    init_values=None,
    constraints=None,
    piecewise_steps=1,
    seed=42,
    init_spread=0.1,
    pulse_constraints=None,
    param_transform=None,
    n_experimental_params=None,
    manifold=None,
):
    """Build a Parameters bundle from the raw test fixtures.

    Helper for tests that need to construct a ``Geope`` from the
    Heisenberg / full Pauli basis fixtures rather than from a
    control dict.
    """
    return Parameters(
        basis=full_basis_2q,
        projected_basis=projected_basis_2q,
        drift_basis=drift_basis,
        drift_values=drift_values,
        init_values=init_values,
        target=cnot,
        piecewise_steps=piecewise_steps,
        constraints=constraints,
        pulse_constraints=pulse_constraints,
        init_spread=init_spread,
        seed=seed,
        manifold=manifold,
        param_transform=param_transform,
        n_experimental_params=n_experimental_params,
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def cnot():
    return jnp.array(
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]],
        dtype=complex,
    )


@pytest.fixture
def full_basis_2q():
    """Full 2-qubit Pauli basis (15 elements)."""
    return construct_full_pauli_basis(2)


@pytest.fixture
def projected_basis_2q():
    """Heisenberg 2-qubit basis (9 elements ⊂ 15) — a proper subset of the full basis."""
    return construct_Heisenberg_pauli_basis(2)


@pytest.fixture
def params_2q(cnot, full_basis_2q, projected_basis_2q):
    return _params_2q(cnot, full_basis_2q, projected_basis_2q)


@pytest.fixture
def geope_2q(params_2q):
    return Geope(params_2q)


# ---------------------------------------------------------------------------
# Tests — find_row_space
# ---------------------------------------------------------------------------


class TestFindRowSpace:
    def test_rank_deficient(self):
        """Rank-2 matrix in 3-col space ⇒ the null direction's column is zeroed."""
        omegas = jnp.array(
            [
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]],
            ]
        )
        row_space, num = find_row_space(omegas, None)
        assert int(num) == 2
        assert row_space.shape == (3, 3)
        np.testing.assert_allclose(
            row_space @ row_space.T, np.diag([1.0, 1.0, 0.0]), atol=1e-14
        )

    def test_full_rank(self):
        omegas = jnp.array(
            [
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            ]
        )
        _, num = find_row_space(omegas, None)
        assert int(num) == 3

    def test_basis_is_thin_and_spans_the_row_space(self):
        rng = np.random.default_rng(0)
        # 4 gates of 5 parameters each, in a 3-dimensional algebra.
        omegas = jnp.asarray(rng.normal(size=(4, 5, 3)))
        row_space, num = find_row_space(omegas, None)
        assert int(num) == 3
        assert row_space.shape == (20, 3)
        np.testing.assert_allclose(row_space.T @ row_space, np.eye(3), atol=1e-14)
        jac = np.concatenate(omegas, axis=0).T
        np.testing.assert_allclose(jac @ row_space @ row_space.T, jac, atol=1e-13)

    def test_with_constraints(self):
        omegas = jnp.array(
            [
                [[1.0, 0.0], [0.0, 1.0]],
            ]
        )
        # The two parameters are tied, leaving one feasible direction.
        feasible = _orthonormal_range(jnp.ones((2, 1)))
        row_space, num = find_row_space(omegas, feasible)
        assert int(num) == 1
        assert row_space.shape == (1, 1)

    def test_all_zero_matrix(self):
        """All-zero matrix has rank 0, and an empty row space."""
        omegas = jnp.zeros((1, 3, 4))
        row_space, num = find_row_space(omegas, None)
        assert int(num) == 0
        assert not np.any(row_space)


class TestOrthonormalRange:
    def test_drops_dependent_columns(self):
        rng = np.random.default_rng(2)
        expander = rng.normal(size=(8, 3)) @ rng.normal(size=(3, 5))
        q, inv_s = _orthonormal_range(expander)
        assert q.shape == (8, 3)
        np.testing.assert_allclose(q.T @ q, np.eye(3), atol=1e-14)
        np.testing.assert_allclose(q @ (q.T @ expander), expander, atol=1e-13)
        # inv_s measures a move in the expander's own coordinates.
        x = rng.normal(size=3)
        assert float(jnp.linalg.norm(inv_s * x)) == pytest.approx(
            np.linalg.norm(np.linalg.pinv(expander) @ q @ x)
        )


# ---------------------------------------------------------------------------
# Tests — the shared null-space gradient step
# ---------------------------------------------------------------------------


def _quartic(phi):
    return jnp.sum(phi**4)


class TestRowSpaceGradientStep:
    """The one step every objective, and every weighted sum, goes through."""

    def _inputs(self, n_gates=3, n_params=4, n_null=5):
        """A pulse, and orthonormal bases of a row space and its null space."""
        rng = np.random.default_rng(1)
        phi = jnp.asarray(rng.normal(size=(n_gates, n_params)))
        q, _ = np.linalg.qr(rng.normal(size=(phi.size, phi.size)))
        return phi, jnp.asarray(q[:, n_null:]), jnp.asarray(q[:, :n_null])

    def _step(self, objective):
        return _row_space_gradient_step(as_weighted_sum(objective).build(None))

    def test_returns_the_moved_pulse_and_the_costs_at_the_old_one(self):
        phi, rs, _ = self._inputs()
        objective = Smoothness() + 2.0 * CustomObjective(_quartic, "quartic")
        new_phi, total, values = self._step(objective)(phi, rs, None, 0.01)
        assert new_phi.shape == phi.shape
        assert values.shape == (2,)
        smooth = Smoothness().build(None)(phi)
        np.testing.assert_allclose(values, [smooth, _quartic(phi)])
        assert total == pytest.approx(float(smooth + 2.0 * _quartic(phi)))

    def test_moves_a_fixed_length_inside_the_null_space(self):
        phi, rs, ns = self._inputs()
        new_phi, _, _ = self._step(Smoothness())(phi, rs, None, 0.03)
        update = (new_phi - phi).reshape(-1)
        assert float(jnp.linalg.norm(update)) == pytest.approx(0.03)
        # Orthonormal null-space basis: the update is its own projection.
        np.testing.assert_allclose(ns @ (ns.T @ update), update, atol=1e-14)

    def test_direction_of_a_sum_is_the_projected_weighted_gradient(self):
        phi, rs, ns = self._inputs()
        objective = 0.7 * Smoothness() + 0.2 * CustomObjective(_quartic, "quartic")
        new_phi, _, _ = self._step(objective)(phi, rs, None, 0.01)
        gradient = 0.7 * jax.grad(Smoothness().build(None))(phi) + 0.2 * jax.grad(
            _quartic
        )(phi)
        direction = -(ns @ (ns.T @ gradient.reshape(-1)))
        expected = 0.01 * direction / jnp.linalg.norm(direction)
        np.testing.assert_allclose((new_phi - phi).reshape(-1), expected, atol=1e-14)

    @pytest.mark.parametrize("n_free, expander_rank", [(9, 9), (10, 7)])
    def test_with_constraints_matches_least_squares_on_the_null_basis(
        self, n_free, expander_rank
    ):
        """The step equals the explicit null-basis solve, length included."""
        phi, _, _ = self._inputs()
        rng = np.random.default_rng(3)
        omegas = rng.normal(size=(3, 4, 5))
        # Neither orthonormal nor, in the second case, of full column rank.
        expander = rng.normal(size=(12, expander_rank)) @ rng.normal(
            size=(expander_rank, n_free)
        )

        feasible = _orthonormal_range(expander)
        row_space, num = find_row_space(jnp.asarray(omegas), feasible)
        new_phi, _, _ = self._step(Smoothness())(phi, row_space, feasible, 0.01)

        jac = np.concatenate(omegas, axis=0).T @ expander
        _, _, vh = np.linalg.svd(jac, full_matrices=True)
        ns = expander @ vh[int(num) :].T
        gradient = np.asarray(jax.grad(Smoothness().build(None))(phi)).reshape(-1)
        x = np.linalg.lstsq(ns, -gradient, rcond=1e-12)[0]
        expected = ns @ (0.01 * x / np.linalg.norm(x))
        np.testing.assert_allclose((new_phi - phi).reshape(-1), expected, atol=1e-13)


# ---------------------------------------------------------------------------
# Tests — Gecko (null-space / auxiliary-cost optimiser)
# ---------------------------------------------------------------------------


class TestGecko:
    # --- construction modes ----------------------------------------------

    def test_from_params(self, params_2q):
        gk = Gecko(params_2q)
        assert gk.params is params_2q

    def test_shares_geope_params(self, geope_2q):
        gk = Gecko(geope_2q.params)
        assert gk.params is geope_2q.params

    def test_reuses_geope_cached_functions(self, geope_2q):
        # Sharing the Parameters reuses the cached (and thus already-compiled)
        # bound manifold instead of rebuilding it.
        gk = Gecko(geope_2q.params)
        assert gk.params.manifold is geope_2q.params.manifold
        assert (
            gk.params.manifold.compute_point is geope_2q.params.manifold.compute_point
        )

    def test_non_parameters_raises(self, geope_2q):
        with pytest.raises(TypeError):
            Gecko(geope_2q)  # a Geope, not its Parameters

    def test_missing_params_raises(self):
        with pytest.raises(TypeError):
            Gecko()

    # --- fidelity preservation + step-count consistency ------------------

    def test_smooth_preserves_fidelity_and_subdivides(self, params_2q):
        g = Geope(params_2q)
        g.optimize(max_steps=400, precision=0.9999)
        f0 = float(g.params.fidelity)
        original_steps = g.params.piecewise_steps

        gk = Gecko(g.params)
        gk.smooth(piecewise_steps_multiplier=3, max_smoothing_steps=30)

        assert abs(float(gk.params.fidelity) - f0) < 5e-3
        new_steps = 3 * original_steps
        # Gecko shares g.params, so subdivision advances the source Geope too.
        assert g.params.piecewise_steps == new_steps
        assert g.params.parameters.shape[0] == new_steps

    def test_empty_null_space_is_detected(self, params_2q):
        # One segment of 9 controls that generate the whole algebra: the
        # Jacobian has full column rank, so there is no direction left to move.
        with pytest.raises(ValueError, match="9 free parameters, rank 9"):
            Gecko(params_2q).smooth(max_smoothing_steps=5)

    def test_empty_null_space_counts_only_unconstrained_parameters(
        self, cnot, full_basis_2q, projected_basis_2q
    ):
        # Tying two of the 9 controls leaves 8 free parameters.
        params = _params_2q(
            cnot,
            full_basis_2q,
            projected_basis_2q,
            constraints=[{1: {"x": 1.0}, 2: {"x": -1.0}}],
        )
        with pytest.raises(ValueError, match="8 free parameters, rank 8"):
            Gecko(params).smooth(max_smoothing_steps=5)

    def test_an_empty_null_space_leaves_the_parameters_untouched(
        self, cnot, full_basis_2q
    ):
        # 5 controls over 2 segments: 10 parameters, still below dim su(4) = 15.
        basis = construct_restricted_pauli_basis(
            2, {1: ["x", "y"], 2: ["x", "y"], (1, 2): ["zz"]}
        )
        params = _params_2q(cnot, full_basis_2q, basis, init_spread=0.5)
        parameters = params.parameters
        params.fidelity = fidelity = _fidelity_now(params)
        with pytest.raises(ValueError, match="10 free parameters, rank 10"):
            Gecko(params).smooth(piecewise_steps_multiplier=2, max_smoothing_steps=5)
        assert params.parameters is parameters
        assert params.piecewise_steps == 1
        assert params.delta_t == 1.0
        assert float(params.fidelity) == pytest.approx(fidelity, abs=1e-13)

    def test_smooth_respects_verbose(self, params_2q, capsys):
        g = Geope(params_2q)
        g.optimize(max_steps=400, precision=0.9999)
        capsys.readouterr()

        # Quiet by default: `verbose` gates every progress line.
        Gecko(g.params).smooth(piecewise_steps_multiplier=2, max_smoothing_steps=5)
        assert capsys.readouterr().out == ""

        Gecko(g.params, verbose=True).smooth(
            piecewise_steps_multiplier=1, max_smoothing_steps=5
        )
        assert "Smoothing" in capsys.readouterr().out

    def test_params_mode_from_subdivided_params(self, params_2q):
        g = Geope(params_2q)
        g.optimize(max_steps=400, precision=0.9999)
        Gecko(g.params).smooth(piecewise_steps_multiplier=2, max_smoothing_steps=10)
        # A Gecko sized from the subdivided params must construct and run.
        gk2 = Gecko(g.params)
        assert gk2.params.piecewise_steps == g.params.piecewise_steps
        gk2.smooth(piecewise_steps_multiplier=1, max_smoothing_steps=5)

    # --- experimental parameters (param_transform) -----------------------

    def _exp_params(self, cnot, full_basis_2q, projected_basis_2q):
        n_exp = projected_basis_2q.lie_algebra_dim
        return _params_2q(
            cnot,
            full_basis_2q,
            projected_basis_2q,
            param_transform=lambda phi: phi,
            n_experimental_params=n_exp,
        )

    def test_experimental_geope_mode(self, cnot, full_basis_2q, projected_basis_2q):
        params = self._exp_params(cnot, full_basis_2q, projected_basis_2q)
        g = Geope(params)
        g.optimize(max_steps=400, precision=0.9999)
        f0 = float(g.params.fidelity)
        gk = Gecko(g.params)
        assert gk._real_params is True
        # Two segments: one alone has a full-rank Jacobian, so no null space.
        gk.speed(
            parameter_indices=(0,),
            piecewise_steps_multiplier=2,
            max_optimization_steps=10,
        )
        assert abs(float(gk.params.fidelity) - f0) < 5e-3

    def test_experimental_params_mode_rewraps(
        self, cnot, full_basis_2q, projected_basis_2q
    ):
        params = self._exp_params(cnot, full_basis_2q, projected_basis_2q)
        g = Geope(params)
        g.optimize(max_steps=400, precision=0.9999)
        gk = Gecko(params=g.params)
        assert gk._real_params is True
        # labels are not allowed under param_transform
        with pytest.raises(ValueError):
            gk.speed(parameter_labels=["XX"], max_optimization_steps=5)


# ---------------------------------------------------------------------------
# Tests — delta_t: subdivision divides the duration, not the parameters (#25)
# ---------------------------------------------------------------------------


class TestDeltaT:
    """Subdivision must be exact for any parametrisation.

    ``expm(dt A) == expm((dt/m) A)^m``, so replicating the segments and
    dividing ``delta_t`` preserves the pulse exactly — including under a
    nonlinear ``param_transform``, where dividing the parameter values is
    wrong (``tau(phi/m) != tau(phi)/m``).
    """

    def _nonlinear_params(self, cnot, full_basis_2q, projected_basis_2q, **kw):
        n_proj = projected_basis_2q.lie_algebra_dim

        def transform(phi):
            # Genuinely nonlinear: tau(phi/m) != tau(phi)/m.
            return 1.5 * jnp.sin(phi)

        return _params_2q(
            cnot,
            full_basis_2q,
            projected_basis_2q,
            piecewise_steps=4,
            param_transform=transform,
            n_experimental_params=n_proj,
            **kw,
        )

    def _fresh_fidelity(self, params):
        return float(
            params.manifold.fidelity_at(
                params.free(), jnp.asarray(params.delta_t, jnp.float64)
            )
        )

    def test_subdivision_is_exact_under_a_nonlinear_transform(
        self, cnot, full_basis_2q, projected_basis_2q
    ):
        params = self._nonlinear_params(cnot, full_basis_2q, projected_basis_2q)
        Geope(params).optimize(max_steps=200, precision=0.999)
        f0 = self._fresh_fidelity(params)
        total0 = params.total_time

        gk = Gecko(params)
        gk.smooth(piecewise_steps_multiplier=2, max_smoothing_steps=0)
        assert params.delta_t == pytest.approx(0.5)
        assert abs(self._fresh_fidelity(params) - f0) < 1e-10

        # Chained subdivisions stay exact and keep the total time invariant.
        gk.smooth(piecewise_steps_multiplier=3, max_smoothing_steps=0)
        assert params.delta_t == pytest.approx(1.0 / 6.0)
        assert params.total_time == pytest.approx(total0)
        assert abs(self._fresh_fidelity(params) - f0) < 1e-10

    def test_subdivision_with_drift_is_exact(
        self, cnot, full_basis_2q, projected_basis_2q
    ):
        from geope.utils import construct_restricted_pauli_basis

        # Disjoint from the Heisenberg projected basis, which owns IZ/ZI/ZZ.
        drift_basis = construct_restricted_pauli_basis(2, {(1, 2): ["xy", "yx"]})
        params = self._nonlinear_params(
            cnot,
            full_basis_2q,
            projected_basis_2q,
            drift_basis=drift_basis,
            drift_values=[0.7, -0.3],
        )
        Geope(params).optimize(max_steps=200, precision=0.999)
        f0 = self._fresh_fidelity(params)
        Gecko(params).smooth(piecewise_steps_multiplier=2, max_smoothing_steps=0)
        # The drift row is scaled by delta_t along with everything else, so a
        # run *with* drift subdivides exactly too.
        assert abs(self._fresh_fidelity(params) - f0) < 1e-10

    def test_smoothing_still_runs_on_the_subdivided_pulse(
        self, cnot, full_basis_2q, projected_basis_2q
    ):
        params = self._nonlinear_params(cnot, full_basis_2q, projected_basis_2q)
        Geope(params).optimize(max_steps=200, precision=0.999)
        f0 = self._fresh_fidelity(params)
        Gecko(params).smooth(piecewise_steps_multiplier=2, max_smoothing_steps=20)
        # Null-space smoothing is first order, so allow the usual slow drift.
        assert abs(float(params.fidelity) - f0) < 5e-3

    def test_zero_step_pass_reports_the_true_fidelity(self, params_2q):
        g = Geope(params_2q)
        g.optimize(max_steps=200, precision=0.999)
        f0 = float(params_2q.fidelity)
        Gecko(params_2q).smooth(piecewise_steps_multiplier=2, max_smoothing_steps=0)
        # Previously a subdivide-only pass overwrote the fidelity with 0.0.
        assert float(params_2q.fidelity) == pytest.approx(f0)
        assert params_2q.delta_t == pytest.approx(0.5)

    def test_bound_experimental_space_is_index_keyed(
        self, cnot, full_basis_2q, projected_basis_2q
    ):
        n_proj = projected_basis_2q.lie_algebra_dim
        params = _params_2q(
            cnot,
            full_basis_2q,
            projected_basis_2q,
            piecewise_steps=4,
            param_transform=lambda phi: phi,
            n_experimental_params=n_proj,
        )
        Geope(params).optimize(max_steps=200, precision=0.999)
        f0 = float(params.fidelity)
        gk = Gecko(params)
        with pytest.raises(ValueError, match="integer-indexed"):
            gk.bound({"XX": (-0.5, 0.5)}, max_bounding_steps=5)
        bound_value = 0.9 * float(jnp.max(jnp.abs(jnp.real(params.parameters[:, 0]))))

        def violation():
            column = jnp.abs(jnp.real(params.parameters[:, 0]))
            return float(jnp.max(jnp.clip(column - bound_value, 0.0)))

        before = violation()
        gk.bound({0: (-bound_value, bound_value)}, max_bounding_steps=50)
        # Null-space bounding is first order and fidelity-preserving, so it
        # reduces the violation rather than hard-clamping it.
        assert violation() < before
        assert abs(float(params.fidelity) - f0) < 5e-3


# ---------------------------------------------------------------------------
# Tests — Gecko.optimize over weighted sums of objectives
# ---------------------------------------------------------------------------

_CNOT = np.eye(4)[[0, 1, 3, 2]].astype(complex)
_XX = 4  # column of "XX" in the Heisenberg projected basis


def _four_segment_params(init_values=None):
    return _params_2q(
        _CNOT,
        construct_full_pauli_basis(2),
        construct_Heisenberg_pauli_basis(2),
        piecewise_steps=4,
        init_values=init_values,
    )


@pytest.fixture(scope="module")
def solved_pulse():
    """A converged 4-segment CNOT pulse, solved once for the optimize tests."""
    params = _four_segment_params()
    Geope(params).optimize(max_steps=200, precision=0.999)
    return np.array(params.parameters)


class TestOptimize:
    def _gecko(self, solved_pulse):
        return Gecko(_four_segment_params(init_values=solved_pulse))

    def _projected(self, gk):
        return jnp.real(
            jnp.asarray(gk.params.parameters[:, gk.params.projected_indices])
        )

    def test_a_weighted_sum_lowers_its_cost_and_keeps_the_fidelity(self, solved_pulse):
        gk = self._gecko(solved_pulse)
        f0 = float(gk.params.fidelity)
        objective = Smoothness() + 0.1 * PulseLength()
        # A zero-step pass only subdivides, so the costs compare like for like.
        gk.optimize(objective, piecewise_steps_multiplier=2, max_steps=0)
        cost = objective.build(gk.params)
        before = float(cost(self._projected(gk))[0])

        gk.optimize(objective, max_steps=30, diff_tol=0.0)

        assert gk.params.piecewise_steps == 8
        assert float(cost(self._projected(gk))[0]) < before
        assert abs(float(gk.params.fidelity) - f0) < 5e-3
        assert set(gk.costs) == {"smoothness", "pulse_length"}

    def test_a_zero_weight_term_is_reported_but_inert(self, solved_pulse):
        alone, monitored = self._gecko(solved_pulse), self._gecko(solved_pulse)
        alone.optimize(Smoothness(), max_steps=10, diff_tol=0.0)
        monitored.optimize(
            Smoothness() + 0 * PeakAmplitude(parameter_indices=(0,)),
            max_steps=10,
            diff_tol=0.0,
        )
        np.testing.assert_allclose(
            monitored.params.parameters, alone.params.parameters, rtol=0, atol=1e-12
        )
        assert monitored.costs["smoothness"] == alone.costs["smoothness"]
        assert monitored.costs["peak_amplitude"] > 0.0

    def test_only_the_weight_ratios_matter(self, solved_pulse):
        a, b = self._gecko(solved_pulse), self._gecko(solved_pulse)
        a.optimize(Smoothness() + 0.5 * PulseLength(), max_steps=10, diff_tol=0.0)
        b.optimize(4 * Smoothness() + 2 * PulseLength(), max_steps=10, diff_tol=0.0)
        np.testing.assert_allclose(
            b.params.parameters, a.params.parameters, rtol=0, atol=1e-10
        )

    def test_bounds_hold_across_a_subdivision(self, solved_pulse):
        gk = self._gecko(solved_pulse)
        f0 = float(gk.params.fidelity)
        limit = 0.9 * float(jnp.max(jnp.abs(self._projected(gk)[:, _XX])))
        violation = BoundViolation({"xx": (-limit, limit)})
        before = float(violation.build(gk.params)(self._projected(gk)))

        gk.optimize(violation, piecewise_steps_multiplier=2, max_steps=50, diff_tol=0.0)

        assert gk.params.piecewise_steps == 8
        assert float(violation.build(gk.params)(self._projected(gk))) < before
        assert abs(float(gk.params.fidelity) - f0) < 5e-3

    def test_a_custom_objective(self, solved_pulse):
        gk = self._gecko(solved_pulse)
        energy = CustomObjective(lambda phi: jnp.sum(phi**2), name="energy")
        before = float(jnp.sum(self._projected(gk) ** 2))
        gk.optimize(energy, max_steps=10, diff_tol=0.0)
        assert "energy" in gk.costs
        assert float(jnp.sum(self._projected(gk) ** 2)) < before

    def test_a_failed_build_leaves_the_parameters_untouched(self, solved_pulse):
        gk = self._gecko(solved_pulse)
        parameters = gk.params.parameters
        with pytest.raises(ValueError):
            gk.optimize(
                PeakAmplitude(parameter_labels=["QQ"]), piecewise_steps_multiplier=2
            )
        # The subdivision ran before the build and was rolled back.
        assert gk.params.piecewise_steps == 4
        assert gk.params.delta_t == 1.0
        assert gk.params.parameters is parameters

    def test_rejects_a_non_objective(self, solved_pulse):
        gk = self._gecko(solved_pulse)
        with pytest.raises(TypeError, match="Objective"):
            gk.optimize(lambda phi: 0.0)

    def test_experimental_space(self, cnot, full_basis_2q, projected_basis_2q):
        params = _params_2q(
            cnot,
            full_basis_2q,
            projected_basis_2q,
            piecewise_steps=4,
            param_transform=lambda phi: phi,
            n_experimental_params=projected_basis_2q.lie_algebra_dim,
        )
        Geope(params).optimize(max_steps=200, precision=0.999)
        f0 = float(params.fidelity)
        limit = 0.9 * float(jnp.max(jnp.abs(jnp.real(params.parameters[:, 0]))))
        gk = Gecko(params)
        gk.optimize(
            PeakAmplitude(parameter_indices=(1,))
            + BoundViolation({0: (-limit, limit)}),
            piecewise_steps_multiplier=2,
            max_steps=20,
        )
        assert set(gk.costs) == {"peak_amplitude", "bound_violation"}
        assert abs(float(params.fidelity) - f0) < 5e-3


# ---------------------------------------------------------------------------
# Tests — delta_t: single-qubit regressions under a nonlinear transform
# ---------------------------------------------------------------------------


def _rabi(phi):
    """Nonlinear transform: tau(phi/m) != tau(phi)/m."""
    return jnp.array([phi[0] * jnp.cos(phi[1]), phi[0] * jnp.sin(phi[1]), 0.0])


def _rx(theta):
    return np.array(
        [
            [np.cos(theta / 2), -1j * np.sin(theta / 2)],
            [-1j * np.sin(theta / 2), np.cos(theta / 2)],
        ],
        dtype=complex,
    )


def _fidelity_now(p):
    """Fidelity recomputed from live state, independent of stored bookkeeping."""
    return float(p.manifold.fidelity_at(p.free(), jnp.asarray(p.delta_t, jnp.float64)))


def _solved_1q(transform=_rabi, *, steps=4):
    """A converged single-qubit solution in experimental space."""
    params = Parameters(
        basis=construct_full_pauli_basis(1),
        control={1: ["x", "y", "z"]},
        target=_rx(np.pi / 3),
        piecewise_steps=steps,
        param_transform=transform,
        n_experimental_params=2,
        init_spread=0.3,
        seed=0,
    )
    Geope(params).optimize(max_steps=400, precision=1 - 1e-9)
    return params


class TestDeltaTRegressions:
    """Subdivision and a changed delta_t, end to end through every consumer."""

    def test_subdivision_is_exact_in_projected_space_with_drift(
        self, cnot, full_basis_2q, projected_basis_2q
    ):
        """Without a transform the drift columns used to be divided by m too."""
        drift_basis = construct_full_pauli_basis(2)
        labels = list(drift_basis.labels)
        keep = [i for i, lab in enumerate(labels) if lab in ("XY", "YZ")]
        params = _params_2q(
            cnot,
            full_basis_2q,
            projected_basis_2q,
            drift_basis=type(drift_basis)(
                np.asarray(drift_basis.basis)[keep], labels=[labels[i] for i in keep]
            ),
            drift_values=np.array([0.2, -0.1]),
            piecewise_steps=2,
        )
        Geope(params)  # writes the drift into the drift columns of `parameters`
        assert np.any(params.parameters[:, params.drift_indices] != 0)
        before = _fidelity_now(params)
        Gecko(params).smooth(piecewise_steps_multiplier=3, max_smoothing_steps=0)
        assert abs(_fidelity_now(params) - before) < 1e-12

    def test_parameters_are_replicated_not_divided(self):
        """phi is untouched; the duration absorbs the 1/m."""
        p = _solved_1q()
        phi_before = np.array(p.parameters)
        Gecko(p).smooth(piecewise_steps_multiplier=2, max_smoothing_steps=0)
        np.testing.assert_array_equal(p.parameters[0], phi_before[0])
        np.testing.assert_array_equal(p.parameters[1], phi_before[0])
        assert p.delta_t == pytest.approx(0.5)

    def test_robust_evaluates_the_subdivided_chart(self):
        """`robust` must score the pulse at the duration after subdivision."""
        p = _solved_1q()
        before = _fidelity_now(p)
        Gecko(p).robust(
            parameter_indices=(0,),
            piecewise_steps_multiplier=2,
            max_optimization_steps=3,
            optimization_rate=1e-3,
        )
        assert float(p.fidelity) == pytest.approx(_fidelity_now(p), abs=1e-12)
        assert abs(_fidelity_now(p) - before) < 5e-3

    @pytest.mark.parametrize("bad", [0.0, -1.0, float("nan")])
    def test_assigning_a_non_positive_delta_t_raises(self, params_2q, bad):
        with pytest.raises(ValueError, match="delta_t must be positive"):
            params_2q.delta_t = bad
        assert params_2q.delta_t == 1.0

    def test_assigning_delta_t_refreshes_the_live_fidelity(self, geope_2q):
        """The live fidelity describes (parameters, delta_t), so it moves too."""
        p = geope_2q.params
        assert p.fidelity is not None
        p.delta_t = 0.5
        assert float(p.fidelity) == pytest.approx(_fidelity_now(p), abs=1e-13)

    def test_geope_uses_a_new_delta_t(self):
        """A Geope run after ``params.delta_t`` changed optimises the new
        duration: the fidelity it reports matches a fresh evaluation there."""
        p = _solved_1q()
        g = Geope(p)
        g.optimize(max_steps=5)
        p.delta_t = 0.5
        g.optimize(max_steps=1)
        assert float(p.fidelity) == pytest.approx(_fidelity_now(p), abs=1e-9)

    def test_grape_uses_a_new_delta_t(self):
        """Grape reports the fidelity *at* the updated parameters, so a stale
        duration shows up as a mismatch against a fresh evaluation."""
        p = _solved_1q()
        g = Grape(p)
        g.optimize(max_steps=1, optimizer=Adam(learning_rate=0.01))
        p.delta_t = 0.5
        g.optimize(max_steps=1, optimizer=Adam(learning_rate=0.01))
        assert float(p.fidelity) == pytest.approx(_fidelity_now(p), abs=1e-9)

    def test_unlisted_bound_indices_are_unbounded(self):
        p = _solved_1q()
        gk = Gecko(p)
        gk.bound({0: (-0.4, 0.4)}, max_bounding_steps=5)
        # Since #51 the bounds live on the objective, not on `Gecko`.
        lower, upper = resolve_bounds(p, ((0, (-0.4, 0.4)),))
        assert np.isneginf(lower[1:]).all()
        assert np.isposinf(upper[1:]).all()
