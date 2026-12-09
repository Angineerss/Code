"""Date-slice long-horizon dollar bars. Never rebuilds bars from ticks.

Warmup bars are loaded so sigma EWMA is continuous at the IS start.
OOS calendar days are refused unless ``allow_oos`` is set (final eval only).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .config import PipelineConfig
from .cusum import select_events

_BARS_RE = re.compile(r"^(?P<symbol>[A-Z0-9]+)_(?P<day>\d{4}-\d{2}-\d{2})_bars\.csv$")


def daterange(start: date, end: date):
    day = start
    while day <= end:
        yield day
        day += timedelta(days=1)


@dataclass
class Coverage:
    requested_start: date
    requested_end: date
    present_days: list[date] = field(default_factory=list)
    missing_days: list[date] = field(default_factory=list)
    oos_files_seen: list[str] = field(default_factory=list)
    n_bars: int = 0
    n_warmup_days: int = 0
    n_is_days: int = 0

    @property
    def is_full_requested(self) -> bool:
        return not self.missing_days

    @property
    def n_missing_days(self) -> int:
        return len(self.missing_days)

    @property
    def n_present_days(self) -> int:
        return len(self.present_days)

    def is_full_is(self, config: PipelineConfig) -> bool:
        expected = (config.is_end - config.universe_start).days + 1
        return self.n_is_days == expected and expected > 0

    def to_dict(self, config: PipelineConfig) -> dict:
        missing_preview = [d.isoformat() for d in self.missing_days[:8]]
        if len(self.missing_days) > 8:
            missing_preview.append(f"... +{len(self.missing_days) - 8} more")
        return {
            "requested": [self.requested_start.isoformat(), self.requested_end.isoformat()],
            "n_present_days": self.n_present_days,
            "n_missing_days": self.n_missing_days,
            "missing_preview": missing_preview,
            "first_present": None if not self.present_days else self.present_days[0].isoformat(),
            "last_present": None if not self.present_days else self.present_days[-1].isoformat(),
            "n_bars": self.n_bars,
            "n_warmup_days": self.n_warmup_days,
            "n_is_days": self.n_is_days,
            "is_full_requested": self.is_full_requested,
            "is_full_is": self.is_full_is(config),
            "oos_files_seen": self.oos_files_seen[:10],
            "production_lock_ok": self.is_full_is(config),
        }


def list_bar_days(run_root: Path, symbol: str) -> list[date]:
    days: list[date] = []
    for path in sorted(run_root.glob(f"{symbol}_*_bars.csv")):
        m = _BARS_RE.match(path.name)
        if not m:
            continue
        days.append(date.fromisoformat(m.group("day")))
    return days


def _prepare_day_bars(bars: pd.DataFrame, offset: int) -> pd.DataFrame:
    out = bars.copy()
    out["start_ts"] = pd.to_datetime(out["start_ts"], utc=True, format="mixed")
    out["end_ts"] = pd.to_datetime(out["end_ts"], utc=True, format="mixed")
    if "bar_id" not in out.columns:
        out["bar_id"] = np.arange(len(out), dtype=np.int64)
    else:
        out["bar_id"] = out["bar_id"].astype(int)
    out["bar_id"] = out["bar_id"] - int(out["bar_id"].min()) + offset
    return out


def load_continuous_bars(
    run_root: Path,
    config: PipelineConfig,
    start: date | None = None,
    end: date | None = None,
    *,
    allow_oos: bool = False,
) -> tuple[pd.DataFrame, Coverage]:
    """Concatenate daily dollar bars and remap bar_id onto a continuous stream.

    Default window is warmup..IS (learning range). OOS days are never loaded
    unless ``allow_oos`` is True.
    """
    lo = start or config.archive_start
    hi = end or config.is_end
    if not allow_oos:
        config.assert_learning_range(lo, hi)

    oos_hits: list[str] = []
    present: list[date] = []
    frames: list[pd.DataFrame] = []
    offset = 0
    for day, path in _iter_bar_paths(run_root, config.symbol):
        split = config.split_for_day(day)
        if split == "oos":
            oos_hits.append(path.name)
            if not allow_oos:
                continue
        if day < lo or day > hi:
            continue
        bars = pd.read_csv(path)
        if bars.empty:
            continue
        bars = _prepare_day_bars(bars, offset)
        frames.append(bars)
        present.append(day)
        offset = int(bars["bar_id"].max()) + 1

    if not allow_oos and oos_hits and hi >= config.oos_start:
        # Loading a range that asked for OOS is already rejected above.
        # Seeing OOS files in the run root is recorded, not loaded.
        pass

    missing = [d for d in daterange(lo, hi) if d not in set(present)]
    if not frames:
        coverage = Coverage(
            requested_start=lo,
            requested_end=hi,
            present_days=[],
            missing_days=missing,
            oos_files_seen=oos_hits,
        )
        return pd.DataFrame(), coverage

    bars_all = pd.concat(frames, ignore_index=True)
    bars_all["log_ret"] = np.log(bars_all["close"].astype(float)).diff()
    if "duration_s" not in bars_all.columns:
        bars_all["duration_s"] = (
            bars_all["end_ts"] - bars_all["start_ts"]
        ).dt.total_seconds()

    coverage = Coverage(
        requested_start=lo,
        requested_end=hi,
        present_days=present,
        missing_days=missing,
        oos_files_seen=oos_hits,
        n_bars=int(len(bars_all)),
        n_warmup_days=sum(1 for d in present if config.split_for_day(d) == "warmup"),
        n_is_days=sum(1 for d in present if config.split_for_day(d) == "is"),
    )
    return bars_all, coverage


def events_from_bars(bars: pd.DataFrame, config: PipelineConfig) -> pd.DataFrame:
    """every_bar events + sign(θ) primary on an already-sliced bar stream."""
    if bars.empty:
        return bars.iloc[0:0]
    usable = bars
    if "close_reason" in bars.columns:
        usable = bars.loc[bars["close_reason"] != "warmup"].reset_index(drop=True)
    return select_events(usable, config)


def _iter_bar_paths(run_root: Path, symbol: str):
    for path in sorted(run_root.glob(f"{symbol}_*_bars.csv")):
        m = _BARS_RE.match(path.name)
        if not m:
            continue
        yield date.fromisoformat(m.group("day")), path
