"""Tests for distance functions and ContextPressureGauge."""

import math
import pytest
import numpy as np

from othismos_llm.context_pressure import (
    ContextPressureGauge,
    ContextPressureMeasurement,
    kl_distance,
    js_distance,
    cosine_distance,
    l2_distance,
    token_overlap,
)


# ---------------------------------------------------------------------------
# kl_distance
# ---------------------------------------------------------------------------


class TestKLDistance:
    def test_identical_distributions(self):
        p = np.array([0.5, 0.3, 0.2])
        assert kl_distance(p, p) == pytest.approx(0.0, abs=1e-10)

    def test_uniform(self):
        p = np.array([0.25, 0.25, 0.25, 0.25])
        assert kl_distance(p, p) == pytest.approx(0.0, abs=1e-10)

    def test_different_distributions_positive(self):
        p = np.array([0.9, 0.1])
        q = np.array([0.1, 0.9])
        assert kl_distance(p, q) > 0.0

    def test_symmetric(self):
        p = np.array([0.8, 0.15, 0.05])
        q = np.array([0.3, 0.4, 0.3])
        assert kl_distance(p, q) == pytest.approx(kl_distance(q, p), rel=1e-8)

    def test_zeros_handled(self):
        """KL should handle zero-probability bins via epsilon smoothing."""
        p = np.array([1.0, 0.0, 0.0])
        q = np.array([0.0, 1.0, 0.0])
        result = kl_distance(p, q)
        assert math.isfinite(result)
        assert result > 0.0


# ---------------------------------------------------------------------------
# js_distance
# ---------------------------------------------------------------------------


class TestJSDistance:
    def test_identical_distributions(self):
        p = np.array([0.5, 0.3, 0.2])
        assert js_distance(p, p) == pytest.approx(0.0, abs=1e-10)

    def test_bounded_by_ln2(self):
        """JSD is bounded by ln(2) ≈ 0.693."""
        p = np.array([1.0, 0.0, 0.0, 0.0])
        q = np.array([0.0, 1.0, 0.0, 0.0])
        assert js_distance(p, q) <= math.log(2) + 1e-6

    def test_symmetric(self):
        p = np.array([0.7, 0.2, 0.1])
        q = np.array([0.1, 0.3, 0.6])
        assert js_distance(p, q) == pytest.approx(js_distance(q, p), rel=1e-8)

    def test_less_than_kl_for_same_input(self):
        """JSD ≤ symmetric KL for the same pair (JSD is a smoothed divergence)."""
        p = np.array([0.9, 0.05, 0.05])
        q = np.array([0.2, 0.5, 0.3])
        assert js_distance(p, q) <= kl_distance(p, q) + 1e-10

    def test_always_finite(self):
        """Unlike KL, JSD is always finite even for disjoint distributions."""
        p = np.array([1.0, 0.0])
        q = np.array([0.0, 1.0])
        assert math.isfinite(js_distance(p, q))


# ---------------------------------------------------------------------------
# cosine_distance
# ---------------------------------------------------------------------------


class TestCosineDistance:
    def test_identical_vectors(self):
        a = np.array([1.0, 2.0, 3.0])
        assert cosine_distance(a, a) == pytest.approx(0.0, abs=1e-10)

    def test_orthogonal(self):
        a = np.array([1.0, 0.0])
        b = np.array([0.0, 1.0])
        assert cosine_distance(a, b) == pytest.approx(1.0, abs=1e-10)

    def test_opposite(self):
        a = np.array([1.0, 0.0])
        b = np.array([-1.0, 0.0])
        assert cosine_distance(a, b) == pytest.approx(2.0, abs=1e-10)

    def test_zero_vector(self):
        a = np.zeros(5)
        b = np.ones(5)
        assert cosine_distance(a, b) == 0.0

    def test_scale_invariant(self):
        a = np.array([1.0, 2.0, 3.0])
        b = np.array([2.0, 4.0, 6.0])
        assert cosine_distance(a, b) == pytest.approx(0.0, abs=1e-10)


# ---------------------------------------------------------------------------
# l2_distance
# ---------------------------------------------------------------------------


class TestL2Distance:
    def test_identical(self):
        a = np.array([1.0, 2.0, 3.0])
        assert l2_distance(a, a) == pytest.approx(0.0, abs=1e-10)

    def test_known_value(self):
        a = np.array([0.0, 0.0])
        b = np.array([3.0, 4.0])
        assert l2_distance(a, b) == pytest.approx(5.0)

    def test_symmetric(self):
        a = np.array([1.0, 2.0, 3.0])
        b = np.array([4.0, 5.0, 6.0])
        assert l2_distance(a, b) == pytest.approx(l2_distance(b, a))


# ---------------------------------------------------------------------------
# token_overlap
# ---------------------------------------------------------------------------


class TestTokenOverlap:
    def test_identical(self):
        tokens = ["hello", "world", "foo"]
        assert token_overlap(tokens, tokens) == 0.0

    def test_disjoint(self):
        a = ["apple", "banana"]
        b = ["cherry", "date"]
        assert token_overlap(a, b) == 1.0

    def test_partial_overlap(self):
        a = ["apple", "banana", "cherry"]
        b = ["banana", "cherry", "date"]
        # intersection = 2, union = 4 → Jaccard = 0.5 → distance = 0.5
        assert token_overlap(a, b) == pytest.approx(0.5)

    def test_empty_both(self):
        assert token_overlap([], []) == 0.0

    def test_one_empty(self):
        assert token_overlap(["a"], []) == 1.0


# ---------------------------------------------------------------------------
# ContextPressureGauge
# ---------------------------------------------------------------------------


class TestContextPressureGauge:
    def test_default_distance_fn(self):
        gauge = ContextPressureGauge()
        assert gauge.current_pressure == 0.0
        assert gauge.mean_pressure == 0.0

    def test_measure_returns_measurement(self):
        gauge = ContextPressureGauge()
        p = np.array([0.5, 0.5])
        q = np.array([0.3, 0.7])
        result = gauge.measure(p, q, context_tokens_dropped=10)
        assert isinstance(result, ContextPressureMeasurement)
        assert result.pressure > 0.0
        assert result.context_tokens_dropped == 10

    def test_current_pressure(self):
        gauge = ContextPressureGauge()
        p = np.array([0.9, 0.1])
        q = np.array([0.1, 0.9])
        gauge.measure(p, q)
        assert gauge.current_pressure > 0.0

    def test_mean_pressure(self):
        gauge = ContextPressureGauge(distance_fn=lambda a, b: 1.0)
        gauge.measure(None, None)
        gauge.measure(None, None)
        assert gauge.mean_pressure == pytest.approx(1.0)

    def test_pressure_trend_flat(self):
        gauge = ContextPressureGauge(distance_fn=lambda a, b: 0.5)
        for _ in range(10):
            gauge.measure(None, None)
        assert gauge.pressure_trend == pytest.approx(0.0, abs=1e-6)

    def test_pressure_trend_rising(self):
        gauge = ContextPressureGauge()
        # Use increasing distance values directly via a custom fn
        pressures = [0.01, 0.02, 0.04, 0.08, 0.16]
        for p in pressures:
            gauge.measure(np.array([1.0]), np.array([1.0]), context_tokens_dropped=0)
            # Override the last measurement's pressure for testing
            gauge._history[-1] = ContextPressureMeasurement(
                pressure=p, context_tokens_dropped=0,
                full_output=None, constrained_output=None,
            )
        assert gauge.pressure_trend > 0.0

    def test_window_size(self):
        gauge = ContextPressureGauge(distance_fn=lambda a, b: 1.0, window_size=5)
        for _ in range(20):
            gauge.measure(None, None)
        assert len(gauge.history) == 5

    def test_pressure_vs_dropped(self):
        gauge = ContextPressureGauge(distance_fn=lambda a, b: 0.3)
        gauge.measure(None, None, context_tokens_dropped=100)
        gauge.measure(None, None, context_tokens_dropped=200)
        pairs = gauge.pressure_vs_dropped()
        assert len(pairs) == 2
        assert pairs[0] == (100, 0.3)
        assert pairs[1] == (200, 0.3)

    def test_custom_distance_fn(self):
        called = [False]
        def my_fn(a, b):
            called[0] = True
            return 42.0
        gauge = ContextPressureGauge(distance_fn=my_fn)
        result = gauge.measure(np.array([1.0]), np.array([2.0]))
        assert called[0]
        assert result.pressure == 42.0

    def test_metadata_preserved(self):
        gauge = ContextPressureGauge()
        result = gauge.measure(
            np.array([1.0]), np.array([0.5]),
            context_tokens_dropped=42,
            model="gpt2",
            drop_from="left",
        )
        assert result.metadata["model"] == "gpt2"
        assert result.metadata["drop_from"] == "left"

    def test_history_is_copy(self):
        gauge = ContextPressureGauge()
        gauge.measure(np.array([1.0]), np.array([0.5]))
        hist = gauge.history
        hist.clear()
        assert len(gauge.history) == 1
