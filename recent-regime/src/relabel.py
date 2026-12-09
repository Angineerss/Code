"""Re-label sliced dollar bars for a (pt, sl, τ) cell. Does not touch ticks."""

from __future__ import annotations

import pandas as pd

from .barriers import apply_triple_barrier
from .config import PipelineConfig
from .features import attach_meta_features


def full_horizon_mask(events: pd.DataFrame, bars: pd.DataFrame, tau: int) -> pd.Series:
    """True when the bar stream still has ``tau`` bars after the event bar.

    Events without a full vertical horizon would be right-censored at the
    last loaded bar (often the IS edge). Drop them rather than fake a timeout.
    """
    id_to_pos = {int(b): i for i, b in enumerate(bars["bar_id"].to_numpy())}
    n = len(bars)
    pos = events["bar_id"].map(id_to_pos)
    return (pos + int(tau)) <= (n - 1)


def relabel(
    events: pd.DataFrame,
    bars: pd.DataFrame,
    config: PipelineConfig,
) -> pd.DataFrame:
    """Apply triple-barrier + meta features for ``config.pt/sl/vertical_bars``."""
    drop_cols = [
        c
        for c in (
            "t1_bar_id",
            "t1_ts",
            "touch_type",
            "ret",
            "y_meta",
            "pt_level",
            "sl_level",
            "sigma",
            "flow_strength",
            "tick_rel",
            "label",
            "ret_t1",
            "sample_weight",
            "split",
        )
        if c in events.columns
    ]
    base = events.drop(columns=drop_cols)
    keep = full_horizon_mask(base, bars, int(config.vertical_bars))
    n_dropped = int((~keep).sum())
    base = base.loc[keep].reset_index(drop=True)
    labeled = apply_triple_barrier(bars, base, config)
    labeled = attach_meta_features(bars, labeled, vol_span=config.barrier_vol_span)
    labeled.attrs["n_dropped_horizon"] = n_dropped
    return labeled


def config_for_cell(
    config: PipelineConfig,
    *,
    pt: float | None = None,
    sl: float | None = None,
    tau: int | None = None,
) -> PipelineConfig:
    overrides = dict(config.__dict__)
    if pt is not None:
        overrides["pt"] = float(pt)
    if sl is not None:
        overrides["sl"] = float(sl)
    if tau is not None:
        overrides["vertical_bars"] = int(tau)
    return PipelineConfig(**overrides)
