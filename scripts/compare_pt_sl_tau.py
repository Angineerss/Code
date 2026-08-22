#!/usr/bin/env python3
"""IS CPCV grid over symmetric pt=sl widths crossed with τ.

Re-labels sliced long-horizon dollar bars (no tick rebuild). Scores the
Random Forest meta model under combinatorial purged CV (N=6, k=2, log-loss).
Purge/embargo default to 1τ. OOS is never loaded or scored.

First Tunable pass (priority): pt / sl / τ. RF hyperparameters stay at
their placeholder values for this run.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import PipelineConfig
from src.meta_samples import add_split_column
from src.paths import long_run_root, results_dir
from src.relabel import config_for_cell, relabel
from src.score import score_meta_cpcv
from src.slice import events_from_bars, load_continuous_bars


def _cell_key(pt: float, sl: float, tau: int) -> str:
    return f"{pt:g},{sl:g}@{tau}"


def main() -> int:
    config = PipelineConfig()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-root", type=Path, default=None)
    p.add_argument(
        "--multipliers",
        type=float,
        nargs="+",
        default=None,
        help="Symmetric pt=sl σ multiples (default: config.pt_sl_multipliers)",
    )
    p.add_argument(
        "--taus",
        type=int,
        nargs="+",
        default=None,
        help="Vertical barrier grid (default: config.vertical_tau_candidates)",
    )
    p.add_argument("--start", default=None, help="Learning-window start YYYY-MM-DD")
    p.add_argument("--end", default=None, help="Learning-window end YYYY-MM-DD")
    p.add_argument("--require-full-is", action="store_true")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    run_root = args.run_root or long_run_root()
    multipliers = [float(x) for x in (args.multipliers or config.pt_sl_multipliers)]
    taus = [int(t) for t in (args.taus or config.vertical_tau_candidates)]
    start = date.fromisoformat(args.start) if args.start else config.archive_start
    end = date.fromisoformat(args.end) if args.end else config.is_end
    config.assert_learning_range(start, end)

    print(
        f"pt/sl × τ CPCV | multipliers={multipliers} | taus={taus} | "
        f"RF placeholder {config.rf_params()} | purge/embargo = 1τ | IS only",
        flush=True,
    )
    bars, coverage = load_continuous_bars(run_root, config, start=start, end=end)
    if bars.empty:
        print(f"No bars under {run_root} for {start}..{end}", file=sys.stderr)
        return 2
    if args.require_full_is and not coverage.is_full_is(config):
        print(
            "Refusing: short IS is incomplete "
            f"(have {coverage.n_is_days} / "
            f"{(config.is_end - config.universe_start).days + 1} IS days).",
            file=sys.stderr,
        )
        return 2

    events = events_from_bars(bars, config)
    events = add_split_column(events, config)
    events = events.loc[events["split"] == "is"].drop(columns=["split"]).reset_index(drop=True)
    print(
        f"loaded events={len(events)} bars={len(bars)} "
        f"days={len(coverage.present_days)} "
        f"{coverage.present_days[0]}..{coverage.present_days[-1]} "
        f"full_is={coverage.is_full_is(config)} missing={coverage.n_missing_days}",
        flush=True,
    )

    results: dict[str, dict] = {}
    n_cells = len(multipliers) * len(taus)
    i = 0
    for m in multipliers:
        for tau in taus:
            i += 1
            print(f"\n=== [{i}/{n_cells}] pt=sl={m:g} τ={tau} ===", flush=True)
            cfg = config_for_cell(config, pt=m, sl=m, tau=tau)
            labeled = relabel(events, bars, cfg)
            metrics = score_meta_cpcv(labeled, cfg)
            results[_cell_key(m, m, tau)] = metrics
            print(json.dumps(metrics, indent=2, default=str), flush=True)

    ranked = [(k, cell) for k, cell in results.items() if "logloss_mean" in cell]
    ranked.sort(key=lambda x: x[1]["logloss_mean"])
    best = ranked[0][0] if ranked else None
    summary = {
        "window": None
        if not coverage.present_days
        else f"{coverage.present_days[0]}..{coverage.present_days[-1]}",
        "coverage": coverage.to_dict(config),
        "split": "is",
        "oos_touched": False,
        "selection_metric": "mean_cpcv_logloss",
        "boundary_policy": "A_purge_embargo_1tau",
        "multipliers": multipliers,
        "taus": taus,
        "rf_placeholder": config.rf_params(),
        "n_cpcv_groups": config.n_cpcv_groups,
        "n_cpcv_test_groups": config.n_cpcv_test_groups,
        "cpcv_paths": config.cpcv_path_count(),
        "n_bars": int(len(bars)),
        "n_events": int(len(events)),
        "results": results,
        "best_cell": best,
        "note": (
            "Selected by mean CPCV logloss on available IS events only; OOS untouched. "
            "Joint pt=sl × τ grid; each cell uses purge/embargo = 1τ. "
            "RF hyperparameters are placeholders (next Tunable pass). "
            + (
                "Partial IS is not a production lock."
                if not coverage.is_full_is(config)
                else "Full short IS was present."
            )
        ),
    }
    text = json.dumps(summary, indent=2, default=str)
    print("\n=== summary ===", flush=True)
    print(text, flush=True)
    out = args.out or (results_dir() / "pt_sl_tau_cpcv.json")
    out.write_text(text + "\n", encoding="utf-8")
    print(f"wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
