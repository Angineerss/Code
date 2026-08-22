"""Short-horizon pipeline config: Locked vs Tunable.

Calendar is frozen and must not be edited:
  Warmup 2023-08-01 .. 2024-01-31  (6 months, 184 UTC days)
  IS     2024-02-01 .. 2026-01-31  (exactly 2 years, 731 UTC days)
  OOS    2026-02-01 .. 2026-08-13  (~6.4 months, 194 UTC days)

Comment tags:
- ``[선정]`` / ``[Locked]`` — already confirmed on the long-horizon CPCV/analysis
- ``[임시값]`` / ``[Tunable]`` — confirm on this short IS via CPCV only
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Literal

BarType = Literal["dollar", "tick_imbalance", "volume_imbalance", "dollar_imbalance"]
CusumMode = Literal["ewm_std", "absolute"]
EventMode = Literal["cusum", "every_bar"]
SessionType = Literal["warmup", "research"]
SplitName = Literal["warmup", "is", "oos", "out_of_universe"]
PrimaryType = Literal["rule_bar_flow_sign", "rule_cusum_sign"]

# Items that cannot be searched here without rebuilding dollar bars from ticks
# (the long-horizon project owns that pipeline).
TUNABLE_REQUIRES_BAR_REBUILD: tuple[str, ...] = (
    "imbalance_ewma_span",
    "max_ticks",
    "initial_expected_ticks",
)

# CPCV search order on this short IS (do not jump ahead).
TUNABLE_CPCV_ORDER: tuple[str, ...] = (
    "pt_sl_tau",
    "random_forest",
    "sigma_ewma_span",
)


@dataclass(frozen=True)
class PipelineConfig:
    # =====================================================================
    # LOCKED — long-horizon CPCV/analysis. Do not change.
    # =====================================================================
    # [Locked] BTCUSDT aggTrades.
    symbol: str = "BTCUSDT"
    market: str = "spot"
    data_type: str = "aggTrades"
    timestamp_storage: str = "UTC"

    # [Locked] short-horizon calendar. Do not move these cuts.
    archive_start: date = date(2023, 8, 1)  # first bar day this project will load
    warmup_end: date = date(2024, 1, 31)
    universe_start: date = date(2024, 2, 1)
    is_end: date = date(2026, 1, 31)
    oos_start: date = date(2026, 2, 1)
    oos_end: date = date(2026, 8, 13)

    # [Locked] dollar bars (dollar imbalance recorded on the bar, clock = T$).
    bar_type: BarType = "dollar"
    imbalance_divisor: int = 650
    imbalance_lookback_days: int = 1
    expected_imbalance_min_mult: float = 0.5  # T$ clip floor vs D
    expected_imbalance_max_mult: float = 2.0  # T$ clip cap vs D
    init_b: float = 0.5
    event_mode: EventMode = "every_bar"
    primary_type: PrimaryType = "rule_bar_flow_sign"
    require_strong_imbalance: bool = False
    require_cusum_flow_agree: bool = False
    primary_objective: str = "high_recall"
    meta_features: tuple[str, ...] = (
        "flow_strength",  # [Locked] |θ| / bar quote
        "sigma",  # [Tunable] definition is locked; span is not
    )
    # [Locked] y=1 only when a later bar hits TP and not SL on that same bar.
    simultaneous_touch_y: int = 0
    timeout_y: int = 0

    # [Locked] CPCV structure + scoring. OOS never used for learning.
    meta_model: str = "random_forest"
    selection_method: str = "cpcv_only"
    cv_method: str = "cpcv"
    selection_metric: str = "logloss"
    n_cpcv_groups: int = 6
    n_cpcv_test_groups: int = 2  # C(6,2)=15
    boundary_purge: bool = True
    boundary_embargo: bool = True

    # Control-clock leftovers kept so copied AFML modules still construct.
    # Not used on the treatment dollar path.
    min_abs_2p1: float = 0.05
    max_abs_2p1: float = 0.15
    max_ticks_mult: float = 2.5
    expected_ticks_min_mult: float = 0.5
    expected_ticks_max_mult: float = 2.0
    cusum_mode: CusumMode = "ewm_std"
    cusum_vol_span: int = 50
    cusum_k: float = 1.0
    cusum_absolute_h: float = 0.001
    session: SessionType = "research"

    # =====================================================================
    # TUNABLE — confirm on this short IS via CPCV. Placeholders until then.
    # =====================================================================
    # [Tunable] sigma length: meta feature + pt/sl wall width. Same series.
    barrier_vol_span: int = 50
    # [Tunable] baked into long-horizon bars; searching it requires a bar rebuild.
    imbalance_ewma_span: int = 50
    # [Tunable] numbers baked into bars; searching requires a bar rebuild.
    initial_expected_ticks: int = 20_000  # init_T
    max_ticks: int = 50_000
    # [Tunable] triple-barrier geometry. Current operating point: 1σ / 1σ / 20.
    pt: float = 1.0
    sl: float = 1.0
    vertical_bars: int = 20
    # [Tunable] None → follow vertical_bars (policy A = 1τ).
    purge_bars: int | None = None
    embargo_bars: int | None = None
    # [Tunable] optional UTC/session filter. Crypto default = none.
    session_filter: str | None = None
    # [Tunable] Random Forest. Placeholders until the RF CPCV pass.
    rf_n_estimators: int = 200
    rf_max_depth: int = 6
    rf_min_samples_leaf: int = 10
    rf_max_features: str = "sqrt"
    rf_random_state: int = 42
    rf_n_jobs: int = -1
    rf_class_weight: str = "balanced_subsample"
    # Search grids for the first CPCV pass (pt/sl/τ).
    pt_sl_multipliers: tuple[float, ...] = (1.0, 1.5, 2.0, 3.0)
    vertical_tau_candidates: tuple[int, ...] = (10, 20, 40, 80)

    extra: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.warmup_end < self.archive_start:
            raise ValueError("warmup_end must be on or after archive_start")
        if self.universe_start != self.warmup_end + timedelta(days=1):
            raise ValueError("IS must start the UTC day after warmup ends")
        if self.oos_start != self.is_end + timedelta(days=1):
            raise ValueError("OOS must start the UTC day after IS ends")
        if self.oos_start > self.oos_end:
            raise ValueError("OOS range is empty")
        if self.universe_start > self.is_end:
            raise ValueError("IS range is empty")
        if self.n_cpcv_groups < 2:
            raise ValueError("n_cpcv_groups must be >= 2")
        if not (1 <= self.n_cpcv_test_groups < self.n_cpcv_groups):
            raise ValueError("n_cpcv_test_groups must be in [1, n_cpcv_groups)")
        if self.selection_method != "cpcv_only":
            raise ValueError("selection_method must be 'cpcv_only'")
        if self.cv_method != "cpcv":
            raise ValueError("cv_method must be 'cpcv'")
        if self.bar_type != "dollar":
            raise ValueError("short-horizon treatment clock is locked to bar_type='dollar'")
        if self.event_mode != "every_bar":
            raise ValueError("short-horizon event filter is locked to every_bar")
        if self.primary_type != "rule_bar_flow_sign":
            raise ValueError("short-horizon primary is locked to sign(θ)")
        if self.require_strong_imbalance:
            raise ValueError("require_strong_imbalance is locked False")
        if self.selection_metric != "logloss":
            raise ValueError("selection_metric is locked to logloss")
        if self.meta_model != "random_forest":
            raise ValueError("meta_model is locked to random_forest")
        if (self.n_cpcv_groups, self.n_cpcv_test_groups) != (6, 2):
            raise ValueError("CPCV is locked to N=6 contiguous groups, k=2")

    def resolved_purge_bars(self) -> int:
        return self.vertical_bars if self.purge_bars is None else self.purge_bars

    def resolved_embargo_bars(self) -> int:
        return self.vertical_bars if self.embargo_bars is None else self.embargo_bars

    def split_for_day(self, day: date) -> SplitName:
        if day < self.archive_start or day > self.oos_end:
            return "out_of_universe"
        if day <= self.warmup_end:
            return "warmup"
        if day <= self.is_end:
            return "is"
        return "oos"

    def warmup_range(self) -> tuple[date, date]:
        return self.archive_start, self.warmup_end

    def is_range(self) -> tuple[date, date]:
        return self.universe_start, self.is_end

    def oos_range(self) -> tuple[date, date]:
        return self.oos_start, self.oos_end

    def learning_range(self) -> tuple[date, date]:
        """Warmup + IS only. OOS is excluded from all learning/structuring defaults."""
        return self.archive_start, self.is_end

    def is_oos_day(self, day: date) -> bool:
        return self.split_for_day(day) == "oos"

    def assert_not_oos_day(self, day: date) -> None:
        if self.is_oos_day(day):
            raise ValueError(
                f"OOS day {day.isoformat()} is locked untouched "
                f"(OOS={self.oos_start}..{self.oos_end}). "
                "Pass allow_oos only for the final evaluation run."
            )

    def assert_learning_range(self, start: date, end: date) -> None:
        if end < start:
            raise ValueError("end must be on or after start")
        if start <= self.oos_end and end >= self.oos_start:
            raise ValueError(
                f"Range {start}..{end} intersects locked OOS "
                f"{self.oos_start}..{self.oos_end}. "
                "Learning/structuring must stay within "
                f"{self.archive_start}..{self.is_end} "
                "(use allow_oos only for final OOS evaluation)."
            )

    def cpcv_path_count(self) -> int:
        """Number of combinatorial CPCV paths: C(n_groups, n_test_groups)."""
        n = self.n_cpcv_groups
        k = self.n_cpcv_test_groups
        if k < 0 or k > n:
            return 0
        num = 1
        den = 1
        for i in range(k):
            num *= n - i
            den *= i + 1
        return num // den

    def rf_params(self) -> dict:
        return {
            "n_estimators": self.rf_n_estimators,
            "max_depth": self.rf_max_depth,
            "min_samples_leaf": self.rf_min_samples_leaf,
            "max_features": self.rf_max_features,
            "random_state": self.rf_random_state,
            "n_jobs": self.rf_n_jobs,
            "class_weight": self.rf_class_weight,
        }
