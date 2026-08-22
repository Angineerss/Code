"""IS-only CPCV scoring of the Random Forest meta model (log-loss)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, log_loss

from .config import PipelineConfig
from .cpcv import cpcv_splits, seconds_per_imbalance_bar
from .features import META_FEATURE_NAMES
from .meta_samples import assert_no_oos_samples, filter_meta_learning_samples
from .sample_weights import label_uniqueness, sample_weights_from_uniqueness


def score_meta_cpcv(labeled: pd.DataFrame, config: PipelineConfig) -> dict:
    """Purged/embargoed CPCV log-loss on IS meta samples only."""
    meta = filter_meta_learning_samples(labeled, config)
    assert_no_oos_samples(meta, config)
    feat_names = [
        c
        for c in META_FEATURE_NAMES
        if c in meta.columns and pd.to_numeric(meta[c], errors="coerce").notna().any()
    ]
    need = feat_names + ["y_meta"]
    extras = _label_extras(labeled, config, feat_names)
    if not feat_names:
        return {"n": int(len(meta)), "error": "no_meta_features", **extras}
    meta = meta.dropna(subset=need).copy()
    if len(meta) < 50:
        return {
            "n": len(meta),
            "error": "too_few_samples",
            "seconds_per_bar": seconds_per_imbalance_bar(meta) if len(meta) else None,
            **extras,
        }

    uniq = label_uniqueness(
        meta["bar_id"].to_numpy(dtype=int),
        meta["t1_bar_id"].to_numpy(dtype=int),
    )
    meta["sample_weight"] = sample_weights_from_uniqueness(uniq)
    X = meta[feat_names].to_numpy(dtype=float)
    y = meta["y_meta"].astype(int).to_numpy()
    w = meta["sample_weight"].to_numpy(dtype=float)

    losses: list[float] = []
    accs: list[float] = []
    n_paths = 0
    train_sizes: list[int] = []
    test_sizes: list[int] = []
    for tr, te in cpcv_splits(meta, config):
        if len(tr) < 30 or len(te) < 5:
            continue
        if len(np.unique(y[tr])) < 2:
            continue
        clf = RandomForestClassifier(**config.rf_params())
        clf.fit(X[tr], y[tr], sample_weight=w[tr])
        proba = clf.predict_proba(X[te])
        classes = list(clf.classes_)
        full = np.zeros((len(te), 2), dtype=float)
        for j, c in enumerate(classes):
            full[:, int(c)] = proba[:, j]
        y_te = y[te]
        losses.append(float(log_loss(y_te, full, labels=[0, 1])))
        accs.append(float(accuracy_score(y_te, (full[:, 1] >= 0.5).astype(int))))
        n_paths += 1
        train_sizes.append(int(len(tr)))
        test_sizes.append(int(len(te)))

    if not losses:
        return {
            "n": int(len(meta)),
            "error": "no_valid_cpcv_paths",
            "seconds_per_bar": seconds_per_imbalance_bar(meta),
            "purge_bars": config.resolved_purge_bars(),
            "embargo_bars": config.resolved_embargo_bars(),
            **extras,
        }
    spb = seconds_per_imbalance_bar(meta)
    return {
        "n": int(len(meta)),
        "n_paths": n_paths,
        "expected_paths": config.cpcv_path_count(),
        "logloss_mean": float(np.mean(losses)),
        "logloss_std": float(np.std(losses)),
        "accuracy_mean": float(np.mean(accs)),
        "train_size_mean": float(np.mean(train_sizes)),
        "test_size_mean": float(np.mean(test_sizes)),
        "seconds_per_bar": spb,
        "purge_bars": config.resolved_purge_bars(),
        "embargo_bars": config.resolved_embargo_bars(),
        "purge_seconds": int(spb * config.resolved_purge_bars()),
        "embargo_seconds": int(spb * config.resolved_embargo_bars()),
        "oos_touched": False,
        **extras,
    }


def _label_extras(labeled: pd.DataFrame, config: PipelineConfig, feat_names: list[str]) -> dict:
    touch = labeled["touch_type"].value_counts().to_dict() if "touch_type" in labeled else {}
    y_rate = None if labeled.empty or "y_meta" not in labeled else float(labeled["y_meta"].mean())
    entropy = None
    if y_rate is not None and 0.0 < y_rate < 1.0:
        entropy = float(-(y_rate * np.log(y_rate) + (1.0 - y_rate) * np.log(1.0 - y_rate)))
    held = None
    if not labeled.empty and {"bar_id", "t1_bar_id"}.issubset(labeled.columns):
        held = (
            pd.to_numeric(labeled["t1_bar_id"], errors="coerce")
            - pd.to_numeric(labeled["bar_id"], errors="coerce")
        )
    return {
        "n_labeled": int(len(labeled)),
        "n_dropped_horizon": int(labeled.attrs.get("n_dropped_horizon", 0)),
        "y_meta_rate": y_rate,
        "label_entropy": entropy,
        "touch_types": {str(k): int(v) for k, v in touch.items()},
        "timeout_rate": float(touch.get("timeout", 0) / len(labeled)) if len(labeled) else None,
        "median_bars_to_touch": None if held is None or held.empty else float(held.median()),
        "p90_bars_to_touch": None if held is None or held.empty else float(held.quantile(0.9)),
        "vertical_bars": config.vertical_bars,
        "pt": config.pt,
        "sl": config.sl,
        "meta_features": feat_names,
        "rf": config.rf_params(),
    }
