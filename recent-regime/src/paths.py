"""Paths to the long-horizon dollar-bar run. Bars are not rebuilt here."""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_LONG_RUN_REL = Path("data") / "runs" / "learning_dollar_lb1_2017-08-17_2024-12-31"


def long_project_root() -> Path:
    env = os.environ.get("AFML_LONG_ROOT")
    if env:
        return Path(env)
    parent = Path(__file__).resolve().parents[1].parent
    # Same repo after the merge: ../long-period. Older layout: ../code.
    for name in ("long-period", "code"):
        sibling = parent / name
        if sibling.exists():
            return sibling
    return Path(r"C:\Users\USER\Projects\code")


def long_run_root(run_rel: Path | str | None = None) -> Path:
    env = os.environ.get("AFML_LONG_RUN_ROOT")
    if env and run_rel is None:
        return Path(env)
    rel = Path(run_rel) if run_rel is not None else DEFAULT_LONG_RUN_REL
    return long_project_root() / rel


def short_project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def results_dir() -> Path:
    dest = short_project_root() / "results"
    dest.mkdir(parents=True, exist_ok=True)
    return dest
