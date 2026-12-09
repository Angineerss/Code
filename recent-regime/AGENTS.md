# AGENTS.md

Short-horizon research pipeline: slice long-run dollar bars → triple-barrier
meta labels → purged/embargoed CPCV. No server, UI, or database.

- Python 3.12. `pip install -r requirements.txt`. Tests: `python -m pytest`.
- Do not rebuild bars from ticks here. Read
  `../long-period/data/runs/learning_dollar_lb1_2017-08-17_2024-12-31`.
- Calendar in `src/config_short.py` is frozen. OOS (`2026-02-01` onward) is
  rejected for learning. CPCV is IS-only, N=6, k=2, scored by log-loss.
- Tunable search order: pt/sl/τ → RF hyperparameters → sigma span.
  Do not search T$ EWMA / max_ticks / init_T without a long-run bar rebuild.
- Tests are synthetic and need no network.
