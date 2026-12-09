"""Dollar-bar closes are the default event times.

``event_mode='every_bar'`` is locked on the short-horizon project.
CUSUM remains in this module only as unused contrast code from the long run.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import PipelineConfig
from .primary import apply_primary


def ewm_std(values: np.ndarray, span: int) -> np.ndarray:
    s = pd.Series(values, dtype=float)
    return s.ewm(span=span, min_periods=max(span // 2, 2), adjust=False).std().to_numpy()


def every_bar_events(bars: pd.DataFrame) -> pd.DataFrame:
    """Use each bar close as an event time (no primary side yet)."""
    if bars.empty:
        return pd.DataFrame(columns=["bar_id", "event_ts", "threshold"])
    return pd.DataFrame(
        {
            "bar_id": bars["bar_id"].to_numpy(),
            "event_ts": pd.to_datetime(bars["end_ts"], utc=True),
            "threshold": bars["threshold"].to_numpy(dtype=float),
        }
    )


def select_events(bars: pd.DataFrame, config: PipelineConfig) -> pd.DataFrame:
    if config.event_mode != "every_bar":
        raise ValueError("short-horizon event filter is locked to every_bar")
    times = every_bar_events(bars)
    return apply_primary(bars, times, config)
