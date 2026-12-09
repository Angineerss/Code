import numpy as np
import pandas as pd

from src.barriers import apply_triple_barrier
from src.cusum import select_events
from src.features import META_FEATURE_NAMES, attach_meta_features, meta_feature_matrix
from src.relabel import full_horizon_mask, relabel
from tests.helpers import synthetic_bars, tight_config


def test_meta_feature_names_locked_set():
    from src.config import PipelineConfig

    assert META_FEATURE_NAMES == ("flow_strength", "sigma")
    assert PipelineConfig().meta_features == META_FEATURE_NAMES


def test_attach_meta_features_flow_strength():
    bars = pd.DataFrame(
        {
            "bar_id": [0, 1],
            "signed_flow": [2_000_000.0, -1_500_000.0],
            "quote_volume": [2_000_000.0, 2_000_000.0],
            "threshold": [1_000_000.0, 1_000_000.0],
            "log_ret": [0.01, -0.02],
        }
    )
    events = pd.DataFrame({"bar_id": [0, 1], "side": [1, -1]})
    out = attach_meta_features(bars, events, vol_span=2)
    assert abs(out.loc[0, "flow_strength"] - 1.0) < 1e-9
    assert abs(out.loc[1, "flow_strength"] - 0.75) < 1e-9
    assert list(meta_feature_matrix(out).columns) == list(META_FEATURE_NAMES)


def test_every_bar_primary_is_sign_theta():
    bars = synthetic_bars(n=12)
    events = select_events(bars, tight_config())
    assert len(events) == len(bars)
    expected = np.sign(bars["signed_flow"].to_numpy())
    assert np.array_equal(events["side"].to_numpy(), expected)


def test_triple_barrier_y1_only_on_later_bar_tp():
    bars = synthetic_bars(n=30, step=1.0)
    events = pd.DataFrame(
        {
            "bar_id": [0],
            "event_ts": [bars.loc[0, "end_ts"]],
            "side": [1],
            "threshold": [0.01],
        }
    )
    labeled = apply_triple_barrier(bars, events, tight_config(pt=0.01, sl=0.01, vertical_bars=3))
    assert labeled.loc[0, "touch_type"] == "take_profit"
    assert int(labeled.loc[0, "y_meta"]) == 1


def test_same_bar_both_walls_is_y0():
    ts = pd.date_range("2024-06-01", periods=4, freq="1min", tz="UTC")
    bars = pd.DataFrame(
        {
            "bar_id": np.arange(4),
            "start_ts": ts,
            "end_ts": ts + pd.Timedelta(seconds=50),
            "open": [100.0, 100.0, 100.0, 100.0],
            "high": [100.0, 110.0, 100.0, 100.0],
            "low": [100.0, 90.0, 100.0, 100.0],
            "close": [100.0, 100.0, 100.0, 100.0],
            "log_ret": [0.0, 0.0, 0.0, 0.0],
            "signed_flow": 1.0,
            "threshold": 1.0,
        }
    )
    events = pd.DataFrame(
        {
            "bar_id": [0],
            "event_ts": [bars.loc[0, "end_ts"]],
            "side": [1],
            "threshold": [1.0],
        }
    )
    labeled = apply_triple_barrier(
        bars, events, tight_config(pt=0.05, sl=0.05, vertical_bars=3, barrier_vol_span=2)
    )
    assert labeled.loc[0, "touch_type"] == "simultaneous"
    assert int(labeled.loc[0, "y_meta"]) == 0


def test_relabel_drops_incomplete_horizon():
    bars = synthetic_bars(n=10)
    events = select_events(bars, tight_config(vertical_bars=4))
    keep = full_horizon_mask(events, bars, tau=4)
    assert int((~keep).sum()) == 4
    labeled = relabel(events, bars, tight_config(vertical_bars=4, barrier_vol_span=3))
    assert labeled.attrs["n_dropped_horizon"] == 4
    assert len(labeled) == int(keep.sum())
    assert "flow_strength" in labeled.columns
    assert "sigma" in labeled.columns
