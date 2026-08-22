"""Compatibility shim: AFML modules import ``PipelineConfig`` from here.

The short-horizon source of truth is ``config_short.py``.
"""

from .config_short import (
    TUNABLE_CPCV_ORDER,
    TUNABLE_REQUIRES_BAR_REBUILD,
    BarType,
    CusumMode,
    EventMode,
    PipelineConfig,
    PrimaryType,
    SessionType,
    SplitName,
)

__all__ = [
    "PipelineConfig",
    "BarType",
    "CusumMode",
    "EventMode",
    "PrimaryType",
    "SessionType",
    "SplitName",
    "TUNABLE_CPCV_ORDER",
    "TUNABLE_REQUIRES_BAR_REBUILD",
]
