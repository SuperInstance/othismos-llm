"""
LLM pressure analyzer — wraps HuggingFace models for context pressure measurement.

Requires: pip install othismos-llm[transformers]

Usage:
    >>> from othismos_llm import LLMPressureAnalyzer
    >>> analyzer = LLMPressureAnalyzer(model_name="gpt2")
    >>> result = analyzer.measure_context_pressure(
    ...     prompt="The meaning of life is",
    ...     truncate_to=5,
    ... )
    >>> print(result.summary())
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from othismos_llm.context_pressure import (
    ContextPressureGauge,
    cosine_distance,
    l2_distance,
    kl_distance,
    js_distance,
)


@dataclass
class LLMPressureResult:
    """Result of measuring context pressure on a real LLM.

    Attributes:
        pressure: Divergence between full and truncated next-token distributions.
        method: Distance metric used ("js", "kl", "cosine", "l2").
        full_tokens: Number of tokens in the full prompt.
        truncated_tokens: Number of tokens kept after truncation.
        tokens_dropped: full_tokens - truncated_tokens.
        full_next_token_prob: Full-context next-token probability distribution.
        truncated_next_token_prob: Truncated-context next-token probability distribution.
        top5_full: Top-5 (token_id, prob) under full context.
        top5_truncated: Top-5 (token_id, prob) under truncated context.
        metadata: Extra info.
    """

    pressure: float
    method: str
    full_tokens: int
    truncated_tokens: int
    tokens_dropped: int
    full_next_token_prob: np.ndarray
    truncated_next_token_prob: np.ndarray
    top5_full: list[tuple[int, float]]
    top5_truncated: list[tuple[int, float]]
    metadata: dict = field(default_factory=dict)

    @property
    def is_high_pressure(self) -> bool:
        """True if the dropped tokens significantly changed the output.

        For JSD: > 0.1 is notable (scale is [0, ln(2)≈0.693]).
        For KL: > 0.5 nats is notable.
        """
        if self.method == "js":
            return self.pressure > 0.1
        return self.pressure > 0.5

    def summary(self) -> str:
        """Human-readable summary of the measurement."""
        lines = [
            f"Context Pressure: {self.pressure:.4f} ({self.method})",
            f"Tokens: {self.full_tokens} → {self.truncated_tokens} ({self.tokens_dropped} dropped)",
            f"High pressure: {self.is_high_pressure}",
            "",
            "Top-5 next tokens (full context):",
        ]
        for token_id, prob in self.top5_full:
            lines.append(f"  token {token_id}: {prob:.4f}")
        lines.append("")
        lines.append("Top-5 next tokens (truncated context):")
        for token_id, prob in self.top5_truncated:
            lines.append(f"  token {token_id}: {prob:.4f}")
        return "\n".join(lines)


class LLMPressureAnalyzer:
    """Measure context-window pressure in HuggingFace LLMs.

    This is the practical tool: load a model, feed it a prompt, and measure
    how much the next-token distribution shifts when you truncate the context.

    High pressure = the truncated tokens are structurally important.
    Low pressure = safe to truncate.

    Args:
        model_name: HuggingFace model name (e.g., "gpt2", "meta-llama/Llama-2-7b").
        device: "cpu", "cuda", or "auto" (default: auto-detect).
        distance_metric: "js" (Jensen-Shannon, default), "kl", "l2", or "cosine".

    Example:
        >>> analyzer = LLMPressureAnalyzer(model_name="gpt2", distance_metric="js")
        >>> result = analyzer.measure_context_pressure(
        ...     prompt="Alice was beginning to get very tired",
        ...     truncate_to=10,
        ... )
        >>> print(result.summary())
    """

    def __init__(
        self,
        model_name: str = "gpt2",
        device: str = "auto",
        distance_metric: str = "js",
    ):
        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForCausalLM
        except ImportError as e:
            raise ImportError(
                "LLMPressureAnalyzer requires torch and transformers.\n"
                "Install with: pip install othismos-llm[transformers]"
            ) from e

        self.model_name = model_name
        self._torch = torch

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
        self.model.eval()

        self._distance_metric = distance_metric
        self.gauge = ContextPressureGauge(
            distance_fn=self._get_distance_fn(distance_metric)
        )

    def _get_distance_fn(self, name: str) -> callable:
        if name == "kl":
            return kl_distance
        elif name == "js":
            return js_distance
        elif name == "l2":
            return l2_distance
        elif name == "cosine":
            return cosine_distance
        else:
            raise ValueError(f"Unknown metric '{name}'. Use: kl, js, l2, cosine.")

    def _get_next_token_probs(self, input_ids) -> np.ndarray:
        """Get the next-token probability distribution from the model."""
        torch = self._torch
        with torch.no_grad():
            input_ids = input_ids.to(self.device)
            outputs = self.model(input_ids)
            logits = outputs.logits[:, -1, :]
            probs = torch.softmax(logits, dim=-1)
            return probs[0].cpu().numpy()

    def measure_context_pressure(
        self,
        prompt: str,
        truncate_to: int | None = None,
        drop_from: str = "left",
    ) -> LLMPressureResult:
        """Measure how truncating context changes the next-token distribution.

        Args:
            prompt: Input text.
            truncate_to: Number of tokens to keep. If None, uses half.
            drop_from: "left" drops tokens from the beginning (keep recent),
                       "right" drops from the end (keep initial).

        Returns:
            LLMPressureResult with the pressure and probability distributions.

        Raises:
            ValueError: If truncate_to >= prompt length.
        """
        full_ids = self.tokenizer.encode(prompt, return_tensors="pt")
        full_len = full_ids.shape[1]

        if truncate_to is None:
            truncate_to = full_len // 2

        if truncate_to >= full_len:
            raise ValueError(
                f"truncate_to ({truncate_to}) >= full length ({full_len}). "
                f"Nothing to truncate."
            )

        # Full-context probability
        full_probs = self._get_next_token_probs(full_ids)

        # Truncated context
        if drop_from == "left":
            truncated_ids = full_ids[:, -truncate_to:]
        else:
            truncated_ids = full_ids[:, :truncate_to]

        truncated_probs = self._get_next_token_probs(truncated_ids)

        # Compute pressure
        pressure = self.gauge._distance_fn(full_probs, truncated_probs)

        # Record in gauge history
        self.gauge.measure(
            full_output=full_probs,
            constrained_output=truncated_probs,
            context_tokens_dropped=full_len - truncate_to,
        )

        # Top-5 tokens
        top5_full_idx = np.argsort(full_probs)[::-1][:5]
        top5_full = [(int(i), float(full_probs[i])) for i in top5_full_idx]
        top5_trunc_idx = np.argsort(truncated_probs)[::-1][:5]
        top5_trunc = [(int(i), float(truncated_probs[i])) for i in top5_trunc_idx]

        return LLMPressureResult(
            pressure=pressure,
            method=self._distance_metric,
            full_tokens=full_len,
            truncated_tokens=truncate_to,
            tokens_dropped=full_len - truncate_to,
            full_next_token_prob=full_probs,
            truncated_next_token_prob=truncated_probs,
            top5_full=top5_full,
            top5_truncated=top5_trunc,
            metadata={
                "model": self.model_name,
                "drop_from": drop_from,
                "device": self.device,
            },
        )

    def find_safe_truncation_point(
        self,
        prompt: str,
        max_pressure: float = 0.01,
        min_tokens: int = 10,
    ) -> int:
        """Binary search for the smallest context that stays under max_pressure.

        This answers: "How many tokens can I keep while staying within budget?"

        Args:
            prompt: Input text.
            max_pressure: Maximum acceptable pressure (JSD or KL).
            min_tokens: Minimum tokens to keep.

        Returns:
            Number of tokens to *keep* (from the right) while staying under max_pressure.
        """
        full_ids = self.tokenizer.encode(prompt, return_tensors="pt")
        full_len = full_ids.shape[1]

        if full_len <= min_tokens:
            return full_len

        full_probs = self._get_next_token_probs(full_ids)

        lo, hi = min_tokens, full_len
        best = full_len

        while lo < hi:
            mid = (lo + hi) // 2
            truncated_ids = full_ids[:, -mid:]
            trunc_probs = self._get_next_token_probs(truncated_ids)
            pressure = self.gauge._distance_fn(full_probs, trunc_probs)

            if pressure <= max_pressure:
                best = mid
                hi = mid  # try to truncate more
            else:
                lo = mid + 1

        return best

    def pressure_profile(
        self,
        prompt: str,
        points: int = 10,
    ) -> list[tuple[int, float]]:
        """Measure pressure at multiple truncation levels.

        Returns a list of (tokens_kept, pressure) pairs showing how pressure
        grows as you keep fewer tokens.

        Perfect for visualization — plot tokens_kept on x-axis, pressure on y-axis.

        Args:
            prompt: Input text.
            points: Number of measurement points.

        Returns:
            List of (tokens_kept, pressure) tuples.
        """
        full_ids = self.tokenizer.encode(prompt, return_tensors="pt")
        full_len = full_ids.shape[1]
        full_probs = self._get_next_token_probs(full_ids)

        results: list[tuple[int, float]] = []
        for i in range(points):
            ratio = (i + 1) / points
            keep = max(1, int(full_len * (1 - ratio)))
            if keep >= full_len:
                continue

            truncated_ids = full_ids[:, -keep:]
            trunc_probs = self._get_next_token_probs(truncated_ids)
            pressure = self.gauge._distance_fn(full_probs, trunc_probs)
            results.append((keep, pressure))

        return results
