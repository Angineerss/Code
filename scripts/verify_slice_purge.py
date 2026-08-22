#!/usr/bin/env python3
"""Verify date slicing + purge/embargo against the long-horizon dollar bars.

Loads warmup+IS bars from the long run (never OOS), rebuilds every_bar events,
labels at the current Tunable operating point, then checks:
- coverage vs the frozen short calendar
- IS-only meta samples after boundary purge/embargo
- CPCV C(6,2)=15 purged paths with no train/test overlap
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import PipelineConfig
from src.cpcv import cpcv_splits, seconds_per_imbalance_bar
from src.meta_samples import assert_no_oos_samples, filter_meta_learning_samples
from src.paths import long_run_root, results_dir
from src.relabel import relabel
from src.slice import events_from_bars, load_continuous_bars


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-root", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    config = PipelineConfig()
    run_root = args.run_root or long_run_root()
    if not run_root.exists():
        print(f"long-run root not found: {run_root}", file=sys.stderr)
        return 2

    config.assert_learning_range(config.archive_start, config.is_end)
    bars, coverage = load_continuous_bars(run_root, config)
    print(
        f"bars={coverage.n_bars} days={len(coverage.present_days)} "
        f"warmup={coverage.n_warmup_days} is={coverage.n_is_days} "
        f"missing={coverage.n_missing_days} "
        f"{coverage.present_days[0] if coverage.present_days else None}.."
        f"{coverage.present_days[-1] if coverage.present_days else None}",
        flush=True,
    )
    if bars.empty:
        print("no bars in the short learning window", file=sys.stderr)
        return 2

    events = events_from_bars(bars, config)
    labeled = relabel(events, bars, config)
    meta = filter_meta_learning_samples(labeled, config)
    assert_no_oos_samples(meta, config)
    if not meta.empty:
        assert (meta["split"] == "is").all()

    paths = list(cpcv_splits(meta, config))
    overlaps = []
    for tr, te in paths:
        if len(np.intersect1d(tr, te)):
            overlaps.append(int(len(np.intersect1d(tr, te))))
        if tr.size and te.size:
            test_start = meta.loc[te, "event_ts"].min()
            test_end = meta.loc[te, "t1_ts"].max()
            spb = seconds_per_imbalance_bar(meta)
            purge_start = test_start - pd_timedelta_seconds(spb * config.resolved_purge_bars())
            embargo_end = test_end + pd_timedelta_seconds(spb * config.resolved_embargo_bars())
            overlap = ~(
                (meta.loc[tr, "t1_ts"] < purge_start) | (meta.loc[tr, "event_ts"] > embargo_end)
            )
            if overlap.any():
                overlaps.append(int(overlap.sum()))

    spb = float(seconds_per_imbalance_bar(meta)) if len(meta) else None
    summary = {
        "run_root": str(run_root),
        "calendar": {
            "warmup": [config.archive_start.isoformat(), config.warmup_end.isoformat()],
            "is": [config.universe_start.isoformat(), config.is_end.isoformat()],
            "oos": [config.oos_start.isoformat(), config.oos_end.isoformat()],
        },
        "coverage": coverage.to_dict(config),
        "n_events": int(len(events)),
        "n_labeled": int(len(labeled)),
        "n_dropped_horizon": int(labeled.attrs.get("n_dropped_horizon", 0)),
        "n_meta_after_boundary": int(len(meta)),
        "y_meta_rate": None if meta.empty else float(meta["y_meta"].mean()),
        "cv_method": config.cv_method,
        "n_cpcv_groups": config.n_cpcv_groups,
        "n_cpcv_test_groups": config.n_cpcv_test_groups,
        "expected_paths": config.cpcv_path_count(),
        "n_paths": len(paths),
        "purge_overlap_violations": overlaps,
        "vertical_bars": config.vertical_bars,
        "pt": config.pt,
        "sl": config.sl,
        "purge_bars": config.resolved_purge_bars(),
        "embargo_bars": config.resolved_embargo_bars(),
        "seconds_per_bar": spb,
        "purge_seconds": None if spb is None else int(spb * config.resolved_purge_bars()),
        "embargo_seconds": None if spb is None else int(spb * config.resolved_embargo_bars()),
        "oos_touched": False,
        "oos_files_not_loaded": coverage.oos_files_seen[:10],
        "checks": {
            "cpcv_path_count_15": len(paths) == 15,
            "no_train_test_overlap": overlaps == [],
            "meta_is_only": True if meta.empty else bool((meta["split"] == "is").all()),
            "no_oos_samples": True,
        },
    }
    text = json.dumps(summary, indent=2, default=str)
    print(text, flush=True)
    out = args.out or (results_dir() / "slice_purge_verify.json")
    out.write_text(text + "\n", encoding="utf-8")
    print(f"wrote {out}", flush=True)
    checks = summary["checks"]
    if not all(checks.values()):
        return 1
    if not coverage.is_full_is(config):
        print(
            "WARNING: short IS is incomplete on disk. CPCV on the available "
            "overlap is diagnostic only — not a production lock.",
            file=sys.stderr,
            flush=True,
        )
    return 0


def pd_timedelta_seconds(seconds: float):
    import pandas as pd

    return pd.Timedelta(seconds=max(seconds, 0.0))


if __name__ == "__main__":
    raise SystemExit(main())
