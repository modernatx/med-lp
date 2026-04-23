"""Tests for the normalization module."""

import numpy as np
import pandas as pd

from medlp.normalize import (
    DESCRIPTOR_COLUMNS,
    normalize_scores,
)


def _make_reference_df(n: int = 20) -> pd.DataFrame:
    """Create a synthetic reference DataFrame."""
    rng = np.random.default_rng(42)
    data = {col: rng.normal(size=n) for col in DESCRIPTOR_COLUMNS}
    data["name"] = [f"marketed_{i}" for i in range(n)]
    return pd.DataFrame(data)


def _make_target_df(n: int = 3) -> pd.DataFrame:
    """Create a synthetic target DataFrame."""
    rng = np.random.default_rng(123)
    data = {col: rng.normal(size=n) for col in DESCRIPTOR_COLUMNS}
    data["name"] = [f"new_{i}" for i in range(n)]
    return pd.DataFrame(data)


class TestNormalization:
    def test_output_columns_present(self):
        ref = _make_reference_df()
        target = _make_target_df()
        result = normalize_scores(ref, target)
        assert "total_score" in result.columns
        assert "structure_score" in result.columns
        assert "seq_score" in result.columns
        assert "percentile" in result.columns
        for col in DESCRIPTOR_COLUMNS:
            assert f"{col}_norm" in result.columns

    def test_scores_are_capped(self):
        ref = _make_reference_df()
        target = _make_target_df()
        result = normalize_scores(ref, target)
        for col in DESCRIPTOR_COLUMNS:
            norm_col = f"{col}_norm"
            assert result[norm_col].max() <= 3.0
            assert result[norm_col].min() >= -3.0

    def test_self_normalization(self):
        ref = _make_reference_df()
        result = normalize_scores(ref, ref)
        assert len(result) == len(ref)
        assert "total_score" in result.columns

    def test_percentile_range(self):
        ref = _make_reference_df(50)
        target = _make_target_df(5)
        result = normalize_scores(ref, target)
        assert result["percentile"].min() >= 0
        assert result["percentile"].max() <= 100
