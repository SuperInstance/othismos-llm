"""
Context pressure measurement — projection-free óthismos for LLMs.

Measures how much truncating a model's context changes its output distribution.
High pressure = the truncated tokens are structurally important.
Low pressure = safe to truncate.

Distance functions:
    - kl_distance:        Symmetric KL (Jeffrey's divergence). Unbounded. Information-theoretic.
    - js_distance:        Jensen-Shannon divergence. Bounded in [0, ln(2)]. Symmetric.
    - cosine_distance:    1 - cos(a,b). For embedding/logit vectors. Bounded [0, 2].
    - l2_distance:        Euclidean. Sensitive to magnitude.
    - token_overlap:      Jaccard distance over token sets. For generated text comparison.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class ContextPressureMeasurement:
    """A single pressure measurement between full and constrained outputs.

    Attributes:
        pressure: Divergence between unconstrained and constrained outputs.
        context_tokens_dropped: How many tokens were removed.
        full_output: The unconstrained output (probs, logits, embeddings, or tokens).
        constrained_output: The constrained output.
        method: Name of the distance function used.
        metadata: Extra info (model name, drop direction, etc.).
    """

    pressure: float
    context_tokens_dropped: int
    full_output: Any
    constrained_output: Any
    method: str = "kl_divergence"
    metadata: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Distance functions
# ---------------------------------------------------------------------------


def kl_distance(p: Any, q: Any) -> float:
    """Symmetric KL divergence (Jeffrey's divergence) between two distributions.

    D_JSD-like = D_KL(p‖q) + D_KL(q‖p)

    Properties:
        - 0 if distributions are identical
        - Unbounded above (sensitive to tail differences)
        - Symmetric
        - Information-theoretic interpretation (nats)

    Use when: you want the raw information cost of truncation and care about
    tail behavior.
    """
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)

    eps = 1e-12
    p = p + eps
    q = q + eps
    p = p / p.sum()
    q = q / q.sum()

    kl_pq = np.sum(p * np.log(p / q))
    kl_qp = np.sum(q * np.log(q / p))
    return float(kl_pq + kl_qp)


def js_distance(p: Any, q: Any) -> float:
    """Jensen-Shannon divergence between two distributions.

    JSD = 0.5 * D_KL(p‖m) + 0.5 * D_KL(q‖m), where m = 0.5*(p+q)

    Properties:
        - 0 if distributions are identical
        - Bounded above by ln(2) ≈ 0.693 nats
        - Symmetric and always finite
        - Square root (Jensen-Shannon distance) is a proper metric

    Use when: you want a bounded, stable measure that doesn't blow up on
    tail differences. **Recommended default for most LLM use cases.**
    """
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)

    eps = 1e-12
    p = p + eps
    q = q + eps
    p = p / p.sum()
    q = q / q.sum()

    m = 0.5 * (p + q)
    kl_pm = np.sum(p * np.log(p / m))
    kl_qm = np.sum(q * np.log(q / m))
    return float(0.5 * (kl_pm + kl_qm))


def cosine_distance(a: Any, b: Any) -> float:
    """Cosine distance: 1 - cos(a, b).

    Properties:
        - 0 if vectors are parallel
        - 1 if orthogonal
        - 2 if anti-parallel
        - Scale-invariant (only cares about direction)

    Use when: comparing embedding vectors or when magnitude doesn't matter.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    dot = np.dot(a, b)
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    if norm < 1e-12:
        return 0.0
    return float(1.0 - dot / norm)


def l2_distance(a: Any, b: Any) -> float:
    """Euclidean (L2) distance between two vectors.

    Properties:
        - 0 if identical
        - Unbounded above
        - Sensitive to magnitude differences

    Use when: comparing raw logit vectors and absolute scale matters.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a - b))


def token_overlap(full_tokens: Sequence[str], constrained_tokens: Sequence[str]) -> float:
    """Jaccard distance between two token sequences.

    1 - |intersection| / |union|

    Properties:
        - 0 if identical token sets
        - 1 if completely disjoint
        - Works on token strings, not distributions

    Use when: comparing generated text output rather than probability distributions.
    """
    full_set = set(full_tokens)
    constrained_set = set(constrained_tokens)
    if not full_set and not constrained_set:
        return 0.0
    intersection = len(full_set & constrained_set)
    union = len(full_set | constrained_set)
    return 1.0 - (intersection / union if union > 0 else 0.0)


# ---------------------------------------------------------------------------
# Context pressure gauge
# ---------------------------------------------------------------------------


class ContextPressureGauge:
    """Measure context-window pressure in LLMs.

    The core idea: run your model with full context and with truncated
    context. The "pressure" is the divergence between the two output
    distributions.

        - High pressure → the truncated tokens matter. Don't drop them.
        - Low pressure → the truncated tokens are redundant. Safe to drop.

    Usage:
        >>> from othismos_llm import ContextPressureGauge, js_distance
        >>> gauge = ContextPressureGauge(distance_fn=js_distance)
        >>> result = gauge.measure(
        ...     full_output=full_probs,
        ...     constrained_output=truncated_probs,
        ...     context_tokens_dropped=500,
        ... )
        >>> print(f"Pressure: {result.pressure:.4f}")

    Args:
        distance_fn: Function(output_a, output_b) → float.
            Default: js_distance (bounded, stable, recommended).
        window_size: How many measurements to keep in history.
    """

    def __init__(
        self,
        distance_fn: Callable[[Any, Any], float] | None = None,
        window_size: int = 1000,
    ) -> None:
        self._distance_fn = distance_fn or js_distance
        self._history: list[ContextPressureMeasurement] = []
        self._window = window_size

    def measure(
        self,
        full_output: Any,
        constrained_output: Any,
        context_tokens_dropped: int = 0,
        **metadata,
    ) -> ContextPressureMeasurement:
        """Measure pressure between full and constrained outputs.

        Args:
            full_output: Output with full context (probs, logits, embeddings).
            constrained_output: Output with truncated context.
            context_tokens_dropped: Number of tokens removed.
            **metadata: Extra info attached to the measurement.

        Returns:
            ContextPressureMeasurement with the computed pressure.
        """
        pressure = self._distance_fn(full_output, constrained_output)

        m = ContextPressureMeasurement(
            pressure=pressure,
            context_tokens_dropped=context_tokens_dropped,
            full_output=full_output,
            constrained_output=constrained_output,
            method=metadata.pop("method", self._distance_fn.__name__),
            metadata=metadata,
        )
        self._history.append(m)
        if len(self._history) > self._window:
            self._history = self._history[-self._window:]
        return m

    @property
    def current_pressure(self) -> float:
        """Most recent pressure reading (0.0 if no measurements)."""
        return self._history[-1].pressure if self._history else 0.0

    @property
    def mean_pressure(self) -> float:
        """Mean pressure over all recorded measurements."""
        if not self._history:
            return 0.0
        return float(np.mean([m.pressure for m in self._history]))

    @property
    def pressure_trend(self) -> float:
        """Linear slope of recent pressure (positive = rising).

        Computed over the last min(50, len) measurements.
        """
        if len(self._history) < 2:
            return 0.0
        n = min(len(self._history), 50)
        recent = [m.pressure for m in self._history[-n:]]
        x = np.arange(n)
        slope = np.polyfit(x, recent, 1)[0]
        return float(slope)

    def pressure_vs_dropped(self) -> list[tuple[int, float]]:
        """Pairs of (tokens_dropped, pressure) for scaling analysis."""
        return [(m.context_tokens_dropped, m.pressure) for m in self._history]

    @property
    def history(self) -> list[ContextPressureMeasurement]:
        """All recorded measurements (copy)."""
        return list(self._history)
