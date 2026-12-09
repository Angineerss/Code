import numpy as np
import pandas as pd

from src.cpcv import cpcv_splits
from tests.helpers import tight_config


def test_cpcv_paths_are_purged():
    n = 60
    t0 = pd.date_range("2024-06-01", periods=n, freq="5min", tz="UTC")
    labeled = pd.DataFrame(
        {
            "event_ts": t0,
            "t1_ts": t0 + pd.Timedelta(minutes=10),
            "bar_id": np.arange(n),
            "t1_bar_id": np.arange(n) + 2,
            "y_meta": np.resize([0, 1], n),
        }
    )
    config = tight_config(vertical_bars=2, purge_bars=2, embargo_bars=2)
    paths = list(cpcv_splits(labeled, config))
    assert len(paths) == 15  # C(6,2)
    for train, test in paths:
        assert len(np.intersect1d(train, test)) == 0
        if train.size and test.size:
            test_start = labeled.loc[test, "event_ts"].min()
            test_end = labeled.loc[test, "t1_ts"].max()
            spb = 5 * 60.0
            purge_start = test_start - pd.Timedelta(seconds=spb * config.resolved_purge_bars())
            embargo_end = test_end + pd.Timedelta(seconds=spb * config.resolved_embargo_bars())
            train_t0 = labeled.loc[train, "event_ts"]
            train_t1 = labeled.loc[train, "t1_ts"]
            overlap = ~((train_t1 < purge_start) | (train_t0 > embargo_end))
            assert not overlap.any()
