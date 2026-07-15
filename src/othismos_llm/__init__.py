"""
othismos-llm: Context pressure measurement for LLMs.

Measure how much context truncation changes a model's output distribution.
Answer the question: "How many tokens can I safely drop?"

Quick start (no torch needed):
    >>> from othismos_llm import ContextPressureGauge, kl_distance
    >>> gauge = ContextPressureGauge()
    >>> result = gauge.measure(full_output, constrained_output, context_tokens_dropped=500)
    >>> print(result.pressure)

With a HuggingFace model:
    >>> from othismos_llm import LLMPressureAnalyzer
    >>> analyzer = LLMPressureAnalyzer(model_name="gpt2")
    >>> result = analyzer.measure_context_pressure(prompt="Hello world", truncate_to=5)
    >>> print(result.summary())
"""

from othismos_llm.context_pressure import (
    ContextPressureGauge,
    ContextPressureMeasurement,
    cosine_distance,
    l2_distance,
    token_overlap,
    kl_distance,
    js_distance,
)

__all__ = [
    "ContextPressureGauge",
    "ContextPressureMeasurement",
    "cosine_distance",
    "l2_distance",
    "token_overlap",
    "kl_distance",
    "js_distance",
    "LLMPressureAnalyzer",
    "LLMPressureResult",
]

# Lazy import — only fails if torch/transformers missing
def __getattr__(name):
    if name in ("LLMPressureAnalyzer", "LLMPressureResult"):
        from othismos_llm.analyzer import LLMPressureAnalyzer, LLMPressureResult
        return {"LLMPressureAnalyzer": LLMPressureAnalyzer, "LLMPressureResult": LLMPressureResult}[name]
    raise AttributeError(f"module 'othismos_llm' has no attribute {name!r}")

__version__ = "0.1.0"
