from datetime import date

import pandas as pd
import pytest

from src.config import PipelineConfig
from src.slice import events_from_bars, load_continuous_bars
from tests.helpers import write_day_bars


def _write_window(tmp_path, days, symbol="BTCUSDT"):
    for i, day in enumerate(days):
        write_day_bars(tmp_path / f"{symbol}_{day.isoformat()}_bars.csv", day, n=6, price=100 + i)


def test_slice_remaps_bar_id_and_skips_oos(tmp_path):
    config = PipelineConfig()
    days = [
        date(2024, 1, 31),  # warmup
        date(2024, 2, 1),  # IS
        date(2024, 2, 2),  # IS
        date(2026, 2, 1),  # OOS — must not be loaded
    ]
    _write_window(tmp_path, days)
    bars, coverage = load_continuous_bars(
        tmp_path, config, start=date(2024, 1, 31), end=date(2024, 2, 2)
    )
    assert coverage.n_warmup_days == 1
    assert coverage.n_is_days == 2
    assert "BTCUSDT_2026-02-01_bars.csv" in coverage.oos_files_seen
    assert bars["bar_id"].tolist() == list(range(18))
    assert bars["end_ts"].dt.date.max() == date(2024, 2, 2)
    # log_ret recomputed across the day boundary
    assert bars["log_ret"].isna().sum() == 1
    events = events_from_bars(bars, config)
    assert len(events) == len(bars)
    assert set(events["side"].unique()) == {1}


def test_slice_refuses_oos_range(tmp_path):
    config = PipelineConfig()
    write_day_bars(tmp_path / "BTCUSDT_2026-02-01_bars.csv", date(2026, 2, 1))
    with pytest.raises(ValueError, match="intersects locked OOS"):
        load_continuous_bars(tmp_path, config, start=date(2026, 1, 31), end=date(2026, 2, 1))


def test_coverage_reports_missing_is_days(tmp_path):
    config = PipelineConfig()
    _write_window(tmp_path, [date(2024, 2, 1)])
    _bars, coverage = load_continuous_bars(
        tmp_path, config, start=date(2024, 2, 1), end=date(2024, 2, 3)
    )
    assert coverage.missing_days == [date(2024, 2, 2), date(2024, 2, 3)]
    assert coverage.is_full_requested is False
    assert coverage.is_full_is(config) is False
