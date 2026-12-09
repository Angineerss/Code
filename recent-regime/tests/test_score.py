import numpy as np
import pandas as pd

from src.score import score_meta_cpcv
from tests.helpers import tight_config


def test_score_cpcv_runs_on_synthetic_is_labels():
    n = 120
    t0 = pd.date_range("2024-06-01", periods=n, freq="30min", tz="UTC")
    labeled = pd.DataFrame(
        {
            "event_ts": t0,
            "t1_ts": t0 + pd.Timedelta(minutes=60),
            "bar_id": np.arange(n),
            "t1_bar_id": np.arange(n) + 2,
            "y_meta": np.resize([0, 1], n),
            "flow_strength": np.linspace(0.05, 0.4, n),
            "sigma": np.full(n, 0.002),
            "touch_type": np.resize(["take_profit", "stop_loss"], n),
            "side": np.ones(n, dtype=np.int8),
        }
    )
    metrics = score_meta_cpcv(labeled, tight_config(vertical_bars=2, purge_bars=2, embargo_bars=2))
    assert "error" not in metrics
    assert metrics["expected_paths"] == 15
    # Non-contiguous test pairs can empty the purged train set; those paths are skipped.
    assert 1 <= metrics["n_paths"] <= 15
    assert metrics["oos_touched"] is False
    assert np.isfinite(metrics["logloss_mean"])
