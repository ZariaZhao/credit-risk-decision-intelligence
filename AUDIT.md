# Repo audit (Task A) — 2026-12-02

Severity: **High** = misleads a reader/reviewer or breaks trust; **Medium** = reproducibility/maintainability; **Low** = hygiene.
Status: FIXED = changed in Task A; DEFERRED = belongs to a later card (modelling logic untouched).

## High
| # | Finding | Where | Status |
|---|---|---|---|
| H1 | "Compliant with Fair Lending regulations", "Fairness Check Passed", "Approval Recommended", "ensure transparent and fair credit decisions" — unsupported compliance/pass claims | app.py | FIXED |
| H2 | Hardcoded `MODEL_ACCURACY="82.3%"`, `CURRENT_GENDER_IMPACT=0.0209`, `LAST_UPDATED="2024-12-11"`, `AVERAGE_DEFAULT_RATE=0.22`, "500 samples" — not traceable to any run | app.py | FIXED (read from `outputs/metrics/metrics.json`) |
| H3 | README ends in git merge-conflict markers; structure tree is cut off | README.md | FIXED |
| H4 | SHAP waterfall shows standardised values (e.g. `1.793 = PAY_0`) as if they were the customer's data | app.py, explainability.py | FIXED |
| H5 | README overclaims ("production-style", "regulated banking", "compliant credit decisions"); hardcoded results (0.82 / 0.777 / 0.36, "test N=6,000") | README.md | FIXED (numbers removed; point to metrics.json) |
| H6 | `✅ PASS` / `LOW RISK … Acceptable fairness level` verdicts in console output | explainability.py, fairness_audit.py | FIXED (neutral monitoring wording, with group sizes) |

## Medium
| # | Finding | Where | Status |
|---|---|---|---|
| M1 | Import styles differ: `src.data_processing` (main.py) vs `data_processing` (explainability, fairness_audit) — one of them always fails | main.py, src/* | FIXED (`src.` everywhere; run as `python -m src.x`) |
| M2 | Unseeded `np.random.choice` for the SHAP sample | explainability.py | FIXED (fixed seed 42) |
| M3 | Outputs (PNG/HTML) written to cwd; app reads from cwd | explainability.py, app.py | FIXED (`outputs/figures/`) |
| M4 | No metrics file at all, so nothing downstream can be traceable | model_training.py | FIXED minimally (writes accuracy/AUC/sizes/date; no modelling change) |
| M5 | Only a train/test split; no validation set | data_processing.py | FIXED in Card B (60/20/20) |
| M6 | EDA cleaning decisions not applied in the pipeline | data_processing.py | FIXED in Card B (recode, no deletion; see chat report) |
| M7 | Default 0.5 cutoff; uncalibrated scores; ROADMAP "≈0.14" unvalidated | model_training.py, ROADMAP.md | Calibration FIXED in Card B; threshold pending Zaria's functions |
| M8 | App's synthetic customer copies BILL_AMT1/PAY_AMT1 into all 6 months and sets PAY_2–PAY_6 = 0 | app.py | Caveat shown in UI; DEFERRED |

## Low
| # | Finding | Where | Status |
|---|---|---|---|
| L1 | Stray scratch file `test` | repo root | FIXED (removed) |
| L2 | `use_label_encoder=False` (deprecated), `use_column_width` (deprecated) | model_training.py, app.py | `use_column_width` FIXED; XGBoost arg left (modelling file) |
| L3 | `requirements.txt` unpinned, unused packages | requirements.txt | FIXED in Card B (pinned from the verified run) |
| L4 | Unused `matplotlib`/`pandas` imports | fairness_audit.py | FIXED |
| L5 | Committed `shap_*.png/html` are stale (standardised values, old model run) | repo root | Not copied; regenerate with `python -m src.explainability` |

## Card B outcome (2026-12-04) and remaining issues
FIXED: validation split, calibration (leakage-safe), cost-based threshold with sensitivity, one-time locked test evaluation,
provenance + hash check in the app, pinned requirements, Windows-safe console output.
REMAINING: (1) costs are illustrative; (2) PAY_2-PAY_6 / bill history simplified in the app demo; (3) `--new-experiment`
policy is a guard rail, not a security control; (4) not yet run on Windows or Docker; (5) EAD/LGD/expected loss (Card C),
intervention business case (Card D), transitions/scenarios (Card E) not started; (6) `use_label_encoder` removed, SHAP
explains the uncalibrated XGBoost margin (log-odds), not the isotonic-calibrated probability.
