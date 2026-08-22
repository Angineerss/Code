from datetime import date, timedelta

import pytest

from src.config import PipelineConfig
from src.config_short import TUNABLE_CPCV_ORDER, TUNABLE_REQUIRES_BAR_REBUILD


def test_short_calendar_is_frozen():
    config = PipelineConfig()
    assert config.archive_start == date(2023, 8, 1)
    assert config.warmup_end == date(2024, 1, 31)
    assert config.universe_start == date(2024, 2, 1)
    assert config.is_end == date(2026, 1, 31)
    assert config.oos_start == date(2026, 2, 1)
    assert config.oos_end == date(2026, 8, 13)
    assert config.universe_start == config.warmup_end + timedelta(days=1)
    assert config.oos_start == config.is_end + timedelta(days=1)

    warmup_days = (config.warmup_end - config.archive_start).days + 1
    is_days = (config.is_end - config.universe_start).days + 1
    oos_days = (config.oos_end - config.oos_start).days + 1
    assert warmup_days == 184
    assert is_days == 731
    assert oos_days == 194


def test_split_for_day_warmup_is_oos():
    config = PipelineConfig()
    assert config.split_for_day(date(2023, 7, 31)) == "out_of_universe"
    assert config.split_for_day(date(2023, 8, 1)) == "warmup"
    assert config.split_for_day(date(2024, 1, 31)) == "warmup"
    assert config.split_for_day(date(2024, 2, 1)) == "is"
    assert config.split_for_day(date(2026, 1, 31)) == "is"
    assert config.split_for_day(date(2026, 2, 1)) == "oos"
    assert config.split_for_day(date(2026, 8, 13)) == "oos"
    assert config.split_for_day(date(2026, 8, 14)) == "out_of_universe"


def test_cpcv_structure_locked():
    config = PipelineConfig()
    assert config.cv_method == "cpcv"
    assert config.selection_method == "cpcv_only"
    assert config.selection_metric == "logloss"
    assert config.n_cpcv_groups == 6
    assert config.n_cpcv_test_groups == 2
    assert config.cpcv_path_count() == 15
    with pytest.raises(ValueError, match="N=6"):
        PipelineConfig(n_cpcv_groups=5)


def test_locked_clock_and_label_rules():
    config = PipelineConfig()
    assert config.symbol == "BTCUSDT"
    assert config.bar_type == "dollar"
    assert config.imbalance_divisor == 650
    assert config.imbalance_lookback_days == 1
    assert config.expected_imbalance_min_mult == 0.5
    assert config.expected_imbalance_max_mult == 2.0
    assert config.init_b == 0.5
    assert config.event_mode == "every_bar"
    assert config.primary_type == "rule_bar_flow_sign"
    assert config.require_strong_imbalance is False
    assert config.simultaneous_touch_y == 0
    assert config.timeout_y == 0
    assert config.meta_model == "random_forest"
    assert config.meta_features == ("flow_strength", "sigma")
    with pytest.raises(ValueError, match="every_bar"):
        PipelineConfig(event_mode="cusum")
    with pytest.raises(ValueError, match="bar_type"):
        PipelineConfig(bar_type="dollar_imbalance")


def test_oos_must_follow_is():
    with pytest.raises(ValueError, match="OOS must start"):
        PipelineConfig(is_end=date(2026, 1, 31), oos_start=date(2026, 2, 2))


def test_is_must_follow_warmup():
    with pytest.raises(ValueError, match="IS must start"):
        PipelineConfig(warmup_end=date(2024, 1, 31), universe_start=date(2024, 2, 2))


def test_learning_range_excludes_oos():
    config = PipelineConfig()
    assert config.learning_range() == (date(2023, 8, 1), date(2026, 1, 31))
    assert config.is_oos_day(date(2026, 2, 1))
    assert not config.is_oos_day(date(2026, 1, 31))
    config.assert_not_oos_day(date(2026, 1, 31))
    config.assert_learning_range(date(2023, 8, 1), date(2026, 1, 31))
    with pytest.raises(ValueError, match="OOS day"):
        config.assert_not_oos_day(date(2026, 6, 1))
    with pytest.raises(ValueError, match="intersects locked OOS"):
        config.assert_learning_range(date(2026, 1, 1), date(2026, 2, 1))
    with pytest.raises(ValueError, match="intersects locked OOS"):
        config.assert_learning_range(date(2026, 2, 1), date(2026, 8, 13))


def test_purge_embargo_default_follows_tau():
    config = PipelineConfig()
    assert config.purge_bars is None
    assert config.embargo_bars is None
    assert config.resolved_purge_bars() == config.vertical_bars == 20
    assert config.resolved_embargo_bars() == 20


def test_tunable_search_order_documented():
    assert TUNABLE_CPCV_ORDER[0] == "pt_sl_tau"
    assert "imbalance_ewma_span" in TUNABLE_REQUIRES_BAR_REBUILD
    assert "max_ticks" in TUNABLE_REQUIRES_BAR_REBUILD
    assert "initial_expected_ticks" in TUNABLE_REQUIRES_BAR_REBUILD
