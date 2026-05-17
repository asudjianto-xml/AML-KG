import math
import pytest

from amlkg.scoring import (
    clamp01,
    smooth_threshold_high,
    smooth_threshold_low,
    risk_accumulation,
    weighted_average,
    mad_zscore,
    bounded_zscore,
)


class TestClamp01:
    @pytest.mark.parametrize("x,expected", [(-1.0, 0.0), (0.0, 0.0), (0.5, 0.5), (1.0, 1.0), (1.5, 1.0)])
    def test_clamps(self, x, expected):
        assert clamp01(x) == expected

    def test_nan_returns_zero(self):
        assert clamp01(float("nan")) == 0.0


class TestSmoothThresholds:
    def test_high_above_threshold_is_high(self):
        assert smooth_threshold_high(0.9, 0.8) > 0.5

    def test_high_below_threshold_is_low(self):
        assert smooth_threshold_high(0.5, 0.8) < 0.5

    def test_high_at_threshold_is_half(self):
        assert smooth_threshold_high(0.8, 0.8) == pytest.approx(0.5)

    def test_low_below_threshold_is_high(self):
        assert smooth_threshold_low(0.1, 0.2) > 0.5

    def test_low_above_threshold_is_low(self):
        assert smooth_threshold_low(0.5, 0.2) < 0.5


class TestRiskAccumulation:
    def test_single_risk(self):
        assert risk_accumulation([0.5]) == pytest.approx(0.5)

    def test_multiple_independent_risks(self):
        # 1 - (1 - 0.5)(1 - 0.5)(1 - 0.5) = 0.875
        assert risk_accumulation([0.5, 0.5, 0.5]) == pytest.approx(0.875)

    def test_zero_risks_yield_zero(self):
        assert risk_accumulation([0.0, 0.0]) == 0.0

    def test_certain_risk_yields_one(self):
        assert risk_accumulation([1.0, 0.5]) == 1.0


class TestWeightedAverage:
    def test_simple(self):
        assert weighted_average({"a": 1.0, "b": 0.0}, {"a": 0.7, "b": 0.3}) == pytest.approx(0.7)

    def test_zero_weights_yield_zero(self):
        assert weighted_average({"a": 1.0}, {"a": 0.0}) == 0.0


class TestRobustZscore:
    def test_mad_z_positive_for_outlier(self):
        z = mad_zscore(10, [1, 2, 3, 4, 5])
        assert z > 0

    def test_empty_history_returns_zero(self):
        assert mad_zscore(1.0, []) == 0.0

    def test_bounded_zscore_in_unit_interval(self):
        assert 0.0 <= bounded_zscore(10, [1, 2, 3]) <= 1.0

    def test_bounded_zero_for_at_median(self):
        assert bounded_zscore(3, [1, 2, 3, 4, 5]) == pytest.approx(0.0, abs=0.01)
