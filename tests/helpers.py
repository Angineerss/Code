from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from src.config import PipelineConfig


def tight_config(**kwargs) -> PipelineConfig:
    """Config with small tunable knobs; locked calendar / CPCV / clock unchanged."""
    defaults = dict(
        pt=1.0,
        sl=1.0,
        vertical_bars=5,
        barrier_vol_span=5,
        purge_bars=5,
        embargo_bars=5,
        rf_n_estimators=10,
        rf_max_depth=3,
        rf_min_samples_leaf=2,
        rf_n_jobs=1,
    )
    defaults.update(kwargs)
    return PipelineConfig(**defaults)


def synthetic_bars(
    n: int = 40,
    start: str = "2024-06-01",
    freq: str = "5min",
    start_price: float = 100.0,
    step: float = 0.05,
) -> pd.DataFrame:
    close = start_price + np.arange(n) * step
    ts = pd.date_range(start, periods=n, freq=freq, tz="UTC")
    return pd.DataFrame(
        {
            "bar_id": np.arange(n, dtype=np.int64),
            "start_ts": ts,
            "end_ts": ts + pd.Timedelta(seconds=50),
            "open": close,
            "high": close + 0.2,
            "low": close - 0.2,
            "close": close,
            "quote_volume": np.full(n, 1_000_000.0),
            "signed_flow": np.where(np.arange(n) % 3 == 0, -500_000.0, 500_000.0),
            "threshold": np.full(n, 50_000.0),
            "close_reason": ["dollar"] * n,
            "log_ret": np.concatenate([[np.nan], np.diff(np.log(close))]),
        }
    )


def write_day_bars(path, day: date, n: int = 8, price: float = 100.0) -> None:
    """Write a tiny daily bars.csv matching the long-run schema."""
    ts = pd.date_range(f"{day.isoformat()} 00:00:00", periods=n, freq="3h", tz="UTC")
    close = price + np.arange(n) * 0.1
    df = pd.DataFrame(
        {
            "start_ts": ts,
            "end_ts": ts + pd.Timedelta(minutes=5),
            "open": close,
            "high": close + 0.05,
            "low": close - 0.05,
            "close": close,
            "volume": 1.0,
            "quote_volume": 1_000_000.0,
            "tick_count": 100,
            "buy_ticks": 60,
            "buy_volume": 0.6,
            "sell_volume": 0.4,
            "signed_flow": 200_000.0,
            "threshold": 50_000.0,
            "close_reason": "dollar",
            "expected_ticks": 20_000.0,
            "dollar_threshold": 1_000_000.0,
            "log_ret": np.concatenate([[np.nan], np.diff(np.log(close))]),
            "bar_id": np.arange(n),
            "duration_s": 300.0,
        }
    )
    df.to_csv(path, index=False)
