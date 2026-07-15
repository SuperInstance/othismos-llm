"""
Full demo with a real HuggingFace model (GPT-2).

Requires: pip install othismos-llm[transformers]
Run: python3.11 examples/gpt2_demo.py
"""

import sys
sys.path.insert(0, "src")


def main():
    from othismos_llm import LLMPressureAnalyzer

    print("=" * 64)
    print("  Context Pressure for LLMs — GPT-2 Demo")
    print("=" * 64)

    analyzer = LLMPressureAnalyzer(
        model_name="gpt2",
        device="cpu",
        distance_metric="js",
    )

    prompts = [
        (
            "Short factual",
            "The capital of France is Paris. The capital of Germany is Berlin. "
            "The capital of Japan is",
        ),
        (
            "Long with context",
            "Alice was beginning to get very tired of sitting by her sister "
            "on the bank, and of having nothing to do: once or twice she had "
            "peeped into the book her sister was reading, but it had no "
            'pictures or conversations in it, "and what is the use of a book," '
            'thought Alice "without pictures or conversations?" So she was '
            "considering in her own mind, whether the pleasure of a warm "
            "summer day would feel like",
        ),
        (
            "Code",
            "def fibonacci(n):\n"
            "    if n <= 1:\n"
            "        return n\n"
            "    return fibonacci(n-1) +",
        ),
    ]

    for label, prompt in prompts:
        print(f"\n{'─' * 64}")
        print(f"  {label} ({len(prompt)} chars)")
        print(f"{'─' * 64}")

        # Measure pressure at ~50% truncation
        total_tokens = len(analyzer.tokenizer.encode(prompt))
        truncate_to = max(5, total_tokens // 2)

        result = analyzer.measure_context_pressure(
            prompt=prompt,
            truncate_to=truncate_to,
            drop_from="left",
        )
        print(result.summary())

        # Find safe truncation point
        safe = analyzer.find_safe_truncation_point(prompt, max_pressure=0.01)
        savings = (1 - safe / total_tokens) * 100 if total_tokens > 0 else 0
        print(f"\nSafe truncation: can keep {safe}/{total_tokens} tokens")
        print(f"  Potential savings: {savings:.0f}% context reduction at <0.01 JSD")

    # ── Pressure profile ────────────────────────────────────────────────
    print(f"\n{'─' * 64}")
    print("  Pressure profile (long prompt)")
    print(f"{'─' * 64}")

    long_prompt = prompts[1][1]
    profile = analyzer.pressure_profile(long_prompt, points=8)

    print(f"  {'Tokens kept':>12s}  {'JSD':>8s}  {'Bar':s}")
    for tokens_kept, pressure in profile:
        bar = "█" * int(pressure * 100)
        print(f"  {tokens_kept:12d}  {pressure:8.4f}  {bar}")

    print()
    print("Flat region = redundant tokens (safe to drop).")
    print("Sharp rise = structurally important tokens (keep these).")


if __name__ == "__main__":
    main()
