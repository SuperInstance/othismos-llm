# othismos-llm

**How many tokens can you safely drop from your LLM's context?**

`othismos-llm` measures the **pressure** that context truncation exerts on a language model's output. Instead of guessing how much context you can truncate, measure it.

---

## The Problem

Every LLM has a fixed context window. When you truncate context — for cost, speed, or window limits — you lose information. But not all tokens are equal:

- **Structural tokens** (entity names, code structure, key facts) cause large output shifts when removed → **high pressure**
- **Redundant tokens** (filler, repeated context, boilerplate) barely change the output → **low pressure**

`othismos-llm` gives you a number for that difference.

---

## Quick Start

### Install

```bash
pip install othismos-llm              # core (numpy only)
pip install othismos-llm[transformers]  # + torch, transformers for real models
```

### Concept demo (no model needed)

```python
from othismos_llm import ContextPressureGauge, js_distance
import numpy as np

# Simulate a model's next-token probability distribution
full_probs = np.zeros(1000)
full_probs[42] = 0.80    # confident: token 42
full_probs[100] = 0.10
full_probs[200] = 0.05
full_probs[999] = 0.05

# After dropping critical context — distribution shifts dramatically
truncated_probs = np.zeros(1000)
truncated_probs[42] = 0.30
truncated_probs[100] = 0.30
truncated_probs[200] = 0.20
truncated_probs[999] = 0.20

gauge = ContextPressureGauge(distance_fn=js_distance)
result = gauge.measure(full_probs, truncated_probs, context_tokens_dropped=500)
print(f"Pressure: {result.pressure:.4f}")  # High → don't drop those tokens
```

### Real model demo (GPT-2)

```python
from othismos_llm import LLMPressureAnalyzer

analyzer = LLMPressureAnalyzer(model_name="gpt2", distance_metric="js")

result = analyzer.measure_context_pressure(
    prompt="Alice was beginning to get very tired of sitting by her sister on the bank",
    truncate_to=10,
)
print(result.summary())

# Binary search: how many tokens can you keep under 0.01 JSD?
safe = analyzer.find_safe_truncation_point(
    prompt="Your long prompt here...",
    max_pressure=0.01,
)
print(f"Can safely truncate to {safe} tokens")
```

---

## How It Works

1. **Run the model with full context** → get next-token probability distribution `p_full`
2. **Run the model with truncated context** → get `p_truncated`
3. **Measure the divergence** between `p_full` and `p_truncated` → that's the **pressure**

```
Pressure = Distance(p_full, p_truncated)
```

- **Pressure ≈ 0** → The truncated tokens didn't matter. Output is the same.
- **Pressure >> 0** → The truncated tokens were structurally important. The model would behave differently.

This is **projection-free óthismos**: instead of measuring constraint violations in parameter space (which requires knowing the optimal parameters), we measure behavioral divergence (which only requires observing outputs).

---

## Choosing a Distance Metric

`othismos-llm` provides five distance functions. Here's when to use each:

### Jensen-Shannon Divergence (JSD) — **Recommended default**

```python
from othismos_llm import js_distance
```

- **Bounded**: always in [0, ln(2)] ≈ [0, 0.693]
- **Symmetric**: `JSD(p, q) = JSD(q, p)`
- **Always finite**: handles zero-probability bins gracefully
- **Interpretation**: 0.01 is negligible, 0.1 is notable, 0.5+ is severe

**When to use**: 95% of cases. The boundedness makes it comparable across different prompts and models.

### Symmetric KL (Jeffrey's Divergence)

```python
from othismos_llm import kl_distance
```

- **Unbounded**: can be very large for distributions with sharp differences
- **Sensitive to tails**: small probability differences in rare tokens cause large KL
- **Information-theoretic**: measured in nats

**When to use**: When you specifically care about tail behavior (e.g., does truncation affect the model's ability to predict rare but important tokens?).

### Cosine Distance

```python
from othismos_llm import cosine_distance
```

- **Range**: [0, 2]
- **Scale-invariant**: only cares about direction, not magnitude
- **Not a divergence**: works on raw logit vectors or embeddings, not probabilities

**When to use**: When comparing embedding vectors, or when you care about the direction of the logit vector but not the absolute probabilities.

### L2 (Euclidean) Distance

```python
from othismos_llm import l2_distance
```

- **Unbounded**
- **Sensitive to magnitude**: captures both direction and scale differences

**When to use**: When comparing raw logit vectors and the absolute scale matters (e.g., temperature-scaled models where confidence level is informative).

### Token Overlap (Jaccard)

```python
from othismos_llm import token_overlap
```

- **Range**: [0, 1]
- **Works on text**: compares generated token sets, not distributions
- **Simple**: 1 - |intersection| / |union|

**When to use**: When you don't have probability distributions — only generated text. Useful for evaluating whether two truncations produce different output text.

### Quick Comparison

| Metric | Bounded | Symmetric | Sensitive to | Best for |
|--------|---------|-----------|--------------|----------|
| **JSD** | ✅ [0, 0.693] | ✅ | Distribution shape | **General use** |
| **KL** | ❌ | ✅ (symmetrized) | Tail differences | Rare token analysis |
| **Cosine** | ✅ [0, 2] | ✅ | Direction only | Embeddings |
| **L2** | ❌ | ✅ | Magnitude | Raw logits |
| **Token overlap** | ✅ [0, 1] | ✅ | Set membership | Text output |

---

## Finding Safe Truncation Points

The key question: *"How many tokens can I drop without significantly changing the output?"*

### Method 1: Binary search (`find_safe_truncation_point`)

```python
analyzer = LLMPressureAnalyzer(model_name="gpt2")

# Finds the minimum tokens to keep while staying under max_pressure
safe_tokens = analyzer.find_safe_truncation_point(
    prompt=long_prompt,
    max_pressure=0.01,  # JSD threshold — tunable
    min_tokens=10,
)
# safe_tokens = 45 means: you can truncate to 45 tokens and pressure stays < 0.01
```

The `max_pressure` threshold is your quality budget:

| `max_pressure` | Interpretation | Use case |
|----------------|----------------|----------|
| 0.001 | Nearly identical output | High-stakes (code generation, medical) |
| 0.01 | Negligible difference | Production quality |
| 0.05 | Minor differences acceptable | Drafting, brainstorming |
| 0.1+ | Notable shift | Exploration, summarization |

### Method 2: Pressure profile (`pressure_profile`)

```python
analyzer = LLMPressureAnalyzer(model_name="gpt2")

profile = analyzer.pressure_profile(prompt=long_prompt, points=10)

for tokens_kept, pressure in profile:
    bar = "█" * int(pressure * 100)
    print(f"{tokens_kept:4d} tokens: {pressure:.4f} {bar}")
```

Output:

```
  90 tokens: 0.0023  █
  80 tokens: 0.0051  █
  70 tokens: 0.0089  █
  60 tokens: 0.0150  █
  50 tokens: 0.0312  ███
  40 tokens: 0.0698  ██████
  30 tokens: 0.1421  ██████████████
  20 tokens: 0.2890  ████████████████████████████
  10 tokens: 0.4521  ████████████████████████████████████████████
```

The **knee** (where pressure starts rising sharply) is your natural truncation point. Below the knee, you're dropping structural context.

---

## Using Without a Model

The `ContextPressureGauge` works on any pair of outputs — you don't need a HuggingFace model.

### With an API (OpenAI, Anthropic, etc.)

```python
import numpy as np
from othismos_llm import ContextPressureGauge, js_distance

# Get logprobs from your API of choice
full_logprobs = get_api_logprobs(prompt, full_context)
truncated_logprobs = get_api_logprobs(prompt, truncated_context)

gauge = ContextPressureGauge(distance_fn=js_distance)
result = gauge.measure(
    full_output=full_logprobs,
    constrained_output=truncated_logprobs,
    context_tokens_dropped=500,
)
print(f"Pressure: {result.pressure:.4f}")
```

### With embeddings

```python
from othismos_llm import ContextPressureGauge, cosine_distance

gauge = ContextPressureGauge(distance_fn=cosine_distance)
result = gauge.measure(
    full_output=full_context_embedding,
    constrained_output=truncated_context_embedding,
    context_tokens_dropped=500,
)
```

---

## API Reference

### `ContextPressureGauge`

| Method | Description |
|--------|-------------|
| `measure(full_output, constrained_output, context_tokens_dropped)` | Compute and record pressure |
| `current_pressure` | Most recent pressure value |
| `mean_pressure` | Mean over all measurements |
| `pressure_trend` | Linear slope of recent measurements |
| `pressure_vs_dropped()` | List of `(tokens_dropped, pressure)` pairs |
| `history` | All recorded measurements |

### `LLMPressureAnalyzer`

| Method | Description |
|--------|-------------|
| `measure_context_pressure(prompt, truncate_to, drop_from)` | Full measurement with top-5 tokens |
| `find_safe_truncation_point(prompt, max_pressure, min_tokens)` | Binary search for safe truncation |
| `pressure_profile(prompt, points)` | Pressure at multiple truncation levels |

### Distance Functions

All accept `np.ndarray` (or array-like) and return `float`:

| Function | Signature | Range |
|----------|-----------|-------|
| `js_distance(p, q)` | Distributions | [0, ln(2)] |
| `kl_distance(p, q)` | Distributions | [0, ∞) |
| `cosine_distance(a, b)` | Vectors | [0, 2] |
| `l2_distance(a, b)` | Vectors | [0, ∞) |
| `token_overlap(full_tokens, constrained_tokens)` | Token sequences | [0, 1] |

---

## Examples

Run the examples:

```bash
# No torch/transformers needed — simulated distributions
python3.11 examples/basic_concept.py

# Requires torch + transformers
pip install othismos-llm[transformers]
python3.11 examples/gpt2_demo.py
```

---

## Installation

```bash
# Core (numpy only — for ContextPressureGauge and distance functions)
pip install othismos-llm

# With torch + transformers (for LLMPressureAnalyzer)
pip install othismos-llm[transformers]

# Development
pip install othismos-llm[dev]
```

---

## Connection to Óthismos

`othismos-llm` is the LLM-focused subset of the [óthismos](https://github.com/SuperInstance/othismos) framework.

Óthismos (Greek: ὄθισμος — "pressure, thrust") is a general framework for measuring the force a bounded system exerts against its constraints. It applies at every scale:

- **Neurons**: weight decay residuals during training
- **Models**: context truncation divergence (this package)
- **Systems**: thermal throttling on edge devices
- **Populations**: resource contention in distributed systems

The core insight: **the projection residual** — the gap between what a system *wants* to do and what it *can* do — is a first-class signal for system health, not just a convergence criterion.

For LLMs, the "projection" is context truncation: the model *wants* to see all N tokens, but it's constrained to see only K. The divergence between its full-context and truncated-context outputs measures the cost of that constraint.

The full óthismos framework adds:

- **Phase classification** (Expansion → Resistance → Crisis → Settlement)
- **Burn/Seep/Pop diagnostics** for detecting pathological training
- **Goldilocks zone** estimation for constraint tuning
- **Pressure-driven adaptive control**

→ **[Explore the full óthismos framework →](https://github.com/SuperInstance/othismos)**

---

## License

MIT
