"""
Basic concept demo — works without torch or transformers.

Shows how context pressure works using simulated probability distributions.
Run: python3.11 examples/basic_concept.py
"""

import sys
sys.path.insert(0, "src")

import numpy as np
from othismos_llm import ContextPressureGauge, js_distance, kl_distance, cosine_distance


def main():
    print("=" * 64)
    print("  Context Pressure for LLMs — Concept Demo")
    print("  (No model required — simulated distributions)")
    print("=" * 64)
    print()

    # ── Simulate a vocabulary of 1000 tokens ────────────────────────────
    vocab_size = 1000

    # "Full context" model is confident: token 42 is the clear winner
    full_probs = np.zeros(vocab_size)
    full_probs[42] = 0.80
    full_probs[100] = 0.10
    full_probs[200] = 0.05
    full_probs[999] = 0.05

    # ── High-pressure truncation ────────────────────────────────────────
    # Dropping critical context shifts probability mass dramatically
    high_pressure = np.zeros(vocab_size)
    high_pressure[42] = 0.30
    high_pressure[100] = 0.30
    high_pressure[200] = 0.20
    high_pressure[999] = 0.20

    # ── Low-pressure truncation ─────────────────────────────────────────
    # Dropping irrelevant context barely changes anything
    low_pressure = full_probs.copy()
    low_pressure[42] = 0.78
    low_pressure[100] = 0.12

    gauge = ContextPressureGauge(distance_fn=js_distance)

    # Measure high pressure
    result_hi = gauge.measure(
        full_output=full_probs,
        constrained_output=high_pressure,
        context_tokens_dropped=500,
    )
    print(f"High-pressure truncation (500 tokens dropped):")
    print(f"  JSD pressure:  {result_hi.pressure:.4f}")
    print(f"  → Dropped tokens significantly changed the output distribution.")
    print(f"  → These tokens carry structural information — don't drop them.")
    print()

    # Measure low pressure
    result_lo = gauge.measure(
        full_output=full_probs,
        constrained_output=low_pressure,
        context_tokens_dropped=500,
    )
    print(f"Low-pressure truncation (500 tokens dropped):")
    print(f"  JSD pressure:  {result_lo.pressure:.4f}")
    print(f"  → Dropped tokens barely changed the output distribution.")
    print(f"  → These tokens are redundant — safe to truncate.")
    print()

    # ── Compare distance metrics ────────────────────────────────────────
    print("─" * 64)
    print("Comparing distance metrics on the high-pressure case:")
    print("─" * 64)

    for name, fn in [("Jensen-Shannon", js_distance),
                     ("Symmetric KL",  kl_distance),
                     ("Cosine",        cosine_distance)]:
        val = fn(full_probs, high_pressure)
        print(f"  {name:20s}: {val:.4f}")

    print()
    print("Note: JSD is bounded by ln(2)≈0.693. KL is unbounded.")
    print("Cosine measures direction change, not probability mass shift.")
    print()

    # ── Pressure profile: gradual truncation ────────────────────────────
    print("─" * 64)
    print("Pressure vs. truncation level (simulated):")
    print("─" * 64)

    gauge2 = ContextPressureGauge(distance_fn=js_distance)
    for drop_frac in [0.1, 0.2, 0.3, 0.5, 0.7, 0.9]:
        trunc = full_probs.copy()
        # More aggressive truncation = more distribution shift
        shift = drop_frac * 0.5
        trunc[42] = max(0.01, full_probs[42] - shift)
        trunc[100] = min(0.99, full_probs[100] + shift * 0.5)
        trunc = trunc / trunc.sum()

        r = gauge2.measure(full_probs, trunc, context_tokens_dropped=int(drop_frac * vocab_size))
        bar = "█" * int(r.pressure * 80)
        print(f"  {drop_frac*100:5.0f}% dropped: {r.pressure:.4f} {bar}")

    print()
    print("The pressure curve tells you WHERE the critical tokens are.")
    print("Sharp increase = you're hitting structurally important context.")
    print("Flat region = redundant context that can be safely truncated.")
    print()

    # ── Gauge statistics ────────────────────────────────────────────────
    print("─" * 64)
    print("Gauge statistics (from the profile above):")
    print("─" * 64)
    print(f"  Current pressure:  {gauge2.current_pressure:.4f}")
    print(f"  Mean pressure:     {gauge2.mean_pressure:.4f}")
    print(f"  Pressure trend:    {gauge2.pressure_trend:+.4f} (slope)")
    print()

    print("In a real LLM, these numbers tell you whether your RAG pipeline")
    print("is retrieving the right context, whether your summarization is")
    print("lossy, and how much you can truncate before quality degrades.")


if __name__ == "__main__":
    main()
