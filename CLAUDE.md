# Credit Risk & Bad Debt Decision Intelligence
Independent portfolio case study on UCI Taiwan 2005 credit card data, built for an AGL
Commercial Analyst (Credit & Affordability) application. NOT AGL data, NOT production,
NOT regulatory-compliant.

## Hard rules
1. Inspect existing files before editing. Reuse working code.
2. Never fabricate results. Every number in docs/UI must be read from outputs/metrics/*.json.
3. Split train/validation/test (60/20/20, stratified, fixed seed) before fitting anything.
   The test set is evaluated once, at the very end.
4. Choose model, calibration and threshold using train/validation only.
5. Treat XGBoost scores as uncalibrated until calibration is demonstrated (Brier, reliability curve).
6. Every financial parameter (LGD, EAD proxy, intervention cost, cure rate) is an ASSUMPTION:
   keep it in configs/*.yaml, label it, and always show a sensitivity range.
   If a parameter is missing, stop and ask me. Never invent it.
7. Scenarios are hypothetical, not forecasts. Historical PAY_* transitions are descriptive only.
8. Remove compliance / "fairness passed" claims. Fairness = monitoring metrics with sample sizes.
9. No unnecessary packages or abstractions. Readable Python, type hints, short docstrings.

## Working protocol (every task)
1. EXPLAIN FIRST: explain the concept and formulas with a worked example of 3 toy accounts,
   in plain language. Then STOP and wait for me to type "confirmed".
2. Implement. Decision-critical functions (named in the task) must be < 40 lines, heavily commented.
3. Run tests. Report real output as PASS / FAIL / NOT RUN.
4. Quiz me with 3 interview questions. Wait for my answers. Grade honestly.
5. Stop. Do not start the next task.

## Card-specific constraints (added 2026-12-02)
- Card A/app: if `outputs/metrics/metrics.json` is missing, show "Evaluation not available"; never generate or reuse old numbers.
- Card B: the analytic threshold t* = C_FP / (C_FP + C_FN) holds only if scores are calibrated and costs are fixed per error
  under a binary-decision assumption. Always report together: (a) theoretical t*, (b) validation-set chosen threshold,
  (c) the cost assumptions. Never present 0.14 (ROADMAP back-of-envelope) as the optimal answer.
- Card C onward: the locked test set is used once for final evaluation and the financial report. Do not adjust the model,
  LGD assumptions or threshold after seeing test-set financial results. Develop scenarios on validation data or demo data.
- Provenance (from Card B on): every metrics.json section records model file hash, data file hash, run timestamp, seed,
  key config values and package versions. The app verifies the model/data hashes against the metrics; on mismatch it shows
  "Evaluation not available" instead of the numbers.

## Log
- 2026-12-04: Zaria delegated writing of `cost_at_threshold` / `choose_threshold` to Claude (time pressure) and asked for a worked
  explanation instead. Test set evaluated once via `src/final_evaluation.py` (lock file `outputs/metrics/test_lock.json`);
  `main.py` refuses to retrain while the lock exists unless `--new-experiment` is passed (then later test results are flagged
  as NOT a clean holdout).
