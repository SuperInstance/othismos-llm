"""Tests for LLMPressureAnalyzer — skipped if torch/transformers unavailable."""

import pytest
import numpy as np

# Check if torch + transformers are available
torch_available = True
try:
    import torch  # noqa: F401
    import transformers  # noqa: F401
except ImportError:
    torch_available = False

skip_reason = "torch and transformers not installed (pip install othismos-llm[transformers])"


@pytest.mark.skipif(not torch_available, reason=skip_reason)
class TestLLMPressureAnalyzer:
    """Integration tests requiring a real HuggingFace model (gpt2)."""

    @pytest.fixture(scope="class")
    def analyzer(self):
        from othismos_llm import LLMPressureAnalyzer
        return LLMPressureAnalyzer(model_name="gpt2", device="cpu", distance_metric="js")

    def test_measure_context_pressure(self, analyzer):
        result = analyzer.measure_context_pressure(
            prompt="The capital of France is",
            truncate_to=3,
        )
        assert result.pressure >= 0.0
        assert result.full_tokens > result.truncated_tokens
        assert result.tokens_dropped > 0
        assert len(result.top5_full) == 5
        assert len(result.top5_truncated) == 5

    def test_default_truncation(self, analyzer):
        """If truncate_to is None, it should use half the length."""
        result = analyzer.measure_context_pressure(prompt="Hello world this is a test")
        assert result.truncated_tokens == result.full_tokens // 2

    def test_truncate_too_large_raises(self, analyzer):
        with pytest.raises(ValueError, match="Nothing to truncate"):
            analyzer.measure_context_pressure(
                prompt="Hi",
                truncate_to=100,
            )

    def test_drop_from_right(self, analyzer):
        result = analyzer.measure_context_pressure(
            prompt="The capital of France is",
            truncate_to=3,
            drop_from="right",
        )
        assert result.tokens_dropped > 0

    def test_find_safe_truncation_point(self, analyzer):
        prompt = (
            "Alice was beginning to get very tired of sitting by her sister "
            "on the bank, and of having nothing to do."
        )
        safe = analyzer.find_safe_truncation_point(prompt, max_pressure=0.05)
        assert safe >= 10
        assert safe <= len(analyzer.tokenizer.encode(prompt))

    def test_pressure_profile(self, analyzer):
        prompt = "The quick brown fox jumps over the lazy dog " * 10
        profile = analyzer.pressure_profile(prompt, points=5)
        assert len(profile) > 0
        for tokens_kept, pressure in profile:
            assert tokens_kept > 0
            assert pressure >= 0.0
            assert math.isfinite(pressure)

    def test_result_summary(self, analyzer):
        result = analyzer.measure_context_pressure(
            prompt="The meaning of life is",
            truncate_to=3,
        )
        s = result.summary()
        assert "Context Pressure:" in s
        assert "Top-5" in s

    def test_is_high_pressure_property(self, analyzer):
        result = analyzer.measure_context_pressure(
            prompt="The capital of France is",
            truncate_to=3,
        )
        assert isinstance(result.is_high_pressure, bool)


@pytest.mark.skipif(not torch_available, reason=skip_reason)
class TestLLMPressureResultDataclass:
    def test_high_pressure_threshold_jsd(self):
        from othismos_llm.analyzer import LLMPressureResult
        result = LLMPressureResult(
            pressure=0.5,
            method="js",
            full_tokens=100,
            truncated_tokens=50,
            tokens_dropped=50,
            full_next_token_prob=np.array([0.5, 0.5]),
            truncated_next_token_prob=np.array([0.3, 0.7]),
            top5_full=[(0, 0.5)],
            top5_truncated=[(1, 0.7)],
        )
        assert result.is_high_pressure is True

    def test_low_pressure_threshold_jsd(self):
        from othismos_llm.analyzer import LLMPressureResult
        result = LLMPressureResult(
            pressure=0.001,
            method="js",
            full_tokens=100,
            truncated_tokens=99,
            tokens_dropped=1,
            full_next_token_prob=np.array([0.5, 0.5]),
            truncated_next_token_prob=np.array([0.49, 0.51]),
            top5_full=[(0, 0.5)],
            top5_truncated=[(0, 0.49)],
        )
        assert result.is_high_pressure is False
