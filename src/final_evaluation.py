"""ONE-TIME final holdout evaluation on the locked test set.

Order of operations (hard rules 3-4):
  1. verify that metrics.json belongs to the model/data files on disk,
  2. write the lock file (everything that was chosen on train/validation),
  3. only then touch the test set, once. A lock file makes a second run refuse.
No model, calibration method, threshold or cost assumption is changed here.
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, roc_auc_score

from src import threshold
from src.data_processing import load_and_split_data
from src.fairness_audit import fairness_table
from src.metrics_io import METRICS_PATH, provenance, sha256_file, update_metrics
from src.model_training import CALIBRATED_PATH, XGB_PATH, score_metrics
from src.threshold_selection import SCORES, _stats

DATA_PATH = Path("data/raw/UCI_Credit_Card.csv")
LOCK_PATH = Path("outputs/metrics/test_lock.json")
TEST_SCORES = Path("outputs/predictions/test_scores_locked.csv")
FIG = Path("outputs/figures/reliability_test.png")


def _check_provenance(metrics: dict) -> None:
    """Abort unless the recorded hashes match the files on disk (no version mismatch)."""
    now = {"data": DATA_PATH, "xgb_model": XGB_PATH, "calibrated_model": CALIBRATED_PATH}
    rec = metrics["calibration_val"]["provenance"]["file_sha256"]
    bad = [k for k, v in now.items() if rec.get(k) != sha256_file(v)]
    thr = metrics["threshold_val"]["provenance"]["file_sha256"]
    if thr["val_scores"] != sha256_file(SCORES) or thr["costs_yaml"] != sha256_file(Path("configs/costs.yaml")):
        bad.append("threshold inputs")
    if bad:
        sys.exit(f"ABORT: metrics.json does not match files on disk: {bad}. Re-run main.py and threshold_selection.")


def main() -> None:
    if LOCK_PATH.exists():
        sys.exit(f"ABORT: {LOCK_PATH} exists - the test set has already been evaluated once. Not running again.")
    metrics = json.load(open(METRICS_PATH, encoding="utf-8"))
    for section in ("data", "baselines_val", "calibration_val", "threshold_val"):
        if section not in metrics:
            sys.exit(f"ABORT: section '{section}' missing from metrics.json - run the earlier steps first.")
    _check_provenance(metrics)

    cfg = yaml.safe_load(open("configs/model.yaml", encoding="utf-8"))
    costs = yaml.safe_load(open("configs/costs.yaml", encoding="utf-8"))
    thr_val = metrics["threshold_val"]
    archived = sorted(p.name for p in LOCK_PATH.parent.glob("test_lock_archived_*.json"))

    # ---- 1) LOCK: record everything chosen BEFORE the test set is touched ----
    lock = {
        "locked_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "selected_model": metrics["baselines_val"]["selected_model"],
        "calibration_method": metrics["calibration_val"]["chosen"],
        "thresholds_chosen_on_validation": {
            "base": {k: thr_val["base"][k] for k in ("c_fp", "c_fn", "theoretical_t_star", "validation_chosen_t")},
            **{r: {k: v[k] for k in ("c_fp", "c_fn", "theoretical_t_star", "validation_chosen_t")}
               for r, v in thr_val["sensitivity"].items()}},
        "cost_assumptions": costs,
        "file_sha256": {"data": sha256_file(DATA_PATH), "xgb_model": sha256_file(XGB_PATH),
                        "calibrated_model": sha256_file(CALIBRATED_PATH),
                        "costs_yaml": sha256_file(Path("configs/costs.yaml")),
                        "model_yaml": sha256_file(Path("configs/model.yaml"))},
        "earlier_archived_locks": archived,
    }
    LOCK_PATH.write_text(json.dumps(lock, indent=2), encoding="utf-8")
    print(f"Locked. Evaluating the test set ONCE ... (model={lock['selected_model']}, calibration={lock['calibration_method']})")

    # ---- 2) the single test evaluation ----
    _, _, X_test, _, _, y_test, _ = load_and_split_data(str(DATA_PATH))
    p = joblib.load(CALIBRATED_PATH).predict_proba(X_test)[:, 1]
    y = y_test.to_numpy()
    pd.DataFrame({"y_true": y, "p_final": p, "SEX": X_test["SEX"].to_numpy()}, index=y_test.index).to_csv(TEST_SCORES)

    scores = score_metrics(y_test, p)
    frac, mean_p = calibration_curve(y, p, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", label="perfect calibration")
    ax.plot(mean_p, frac, marker="o", label=f"{lock['calibration_method']} (test)")
    ax.set(xlabel="mean predicted probability", ylabel="observed default rate",
           title=f"Reliability on test set (n={len(y)}), evaluated once")
    ax.legend()
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG, dpi=150, bbox_inches="tight")
    plt.close(fig)

    scenarios = {}
    for name, t in lock["thresholds_chosen_on_validation"].items():
        c_fp, c_fn = t["c_fp"], t["c_fn"]
        scenarios[name] = {
            "c_fp": c_fp, "c_fn": c_fn, "theoretical_t_star": t["theoretical_t_star"],
            "validation_chosen_t": t["validation_chosen_t"],
            "at_validation_chosen": _stats(y, p, t["validation_chosen_t"], c_fp, c_fn),
            "at_theoretical_t_star": _stats(y, p, t["theoretical_t_star"], c_fp, c_fn),
            "at_default_0.5": _stats(y, p, 0.5, c_fp, c_fn),
            "flag_nobody_cost_per_account": float(c_fn * (y == 1).sum() / len(y))}

    # Bootstrap 95% intervals (resample test rows; thresholds stay fixed)
    rng, n = np.random.default_rng(cfg["seed"]), len(y)
    t_base, base = lock["thresholds_chosen_on_validation"]["base"]["validation_chosen_t"], costs["base"]
    boot = {"roc_auc": [], "brier": [], "base_cost_per_account": []}
    for _ in range(1000):
        i = rng.integers(0, n, n)
        boot["roc_auc"].append(roc_auc_score(y[i], p[i]))
        boot["brier"].append(brier_score_loss(y[i], p[i]))
        boot["base_cost_per_account"].append(threshold.cost_at_threshold(y[i], p[i], t_base, base["c_fp"], base["c_fn"]) / n)
    ci95 = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in boot.items()}

    fairness = fairness_table(y_test, pd.Series(p >= t_base, index=y_test.index), X_test["SEX"])
    val_cal = metrics["calibration_val"]["scores"][lock["calibration_method"]]
    result = {
        "evaluated_once": True,
        "clean_holdout": not archived,
        "clean_holdout_note": ("No earlier lock was archived." if not archived else
                               "A previous experiment already looked at this test set: NOT a clean holdout."),
        "n_test": int(n), "default_rate_test": float(y.mean()),
        "scores": scores, "scores_ci95_bootstrap": {k: ci95[k] for k in ("roc_auc", "brier")},
        "validation_scores_same_model": val_cal,
        "mean_predicted_vs_observed": {"mean_predicted": float(p.mean()), "observed_default_rate": float(y.mean())},
        "reliability_10_quantile_bins": {"mean_predicted": mean_p.tolist(), "fraction_defaulted": frac.tolist()},
        "base_scenario_cost_per_account_ci95_bootstrap": ci95["base_cost_per_account"],
        "scenarios": scenarios,
        "fairness_at_base_threshold": {**fairness, "threshold": t_base},
        "notes": ["Costs are ILLUSTRATIVE units, not real costs.",
                  "Thresholds were chosen on validation; nothing was re-tuned after seeing test results.",
                  "Fairness numbers are descriptive point estimates, not a compliance conclusion."],
    }
    update_metrics("test_final", result, provenance({"data": DATA_PATH, "calibrated_model": CALIBRATED_PATH,
                                                     "lock": LOCK_PATH}, cfg["seed"], {"locked": lock["thresholds_chosen_on_validation"]}))
    print(f"TEST  ROC-AUC {scores['roc_auc']:.4f}  PR-AUC {scores['pr_auc']:.4f}  Brier {scores['brier']:.4f}  "
          f"(validation: {val_cal['roc_auc']:.4f} / {val_cal['pr_auc']:.4f} / {val_cal['brier']:.4f})")
    b = scenarios["base"]
    print(f"TEST  base cost/account at locked t={t_base:.2f}: {b['at_validation_chosen']['cost_per_account']:.4f}  "
          f"(at t*: {b['at_theoretical_t_star']['cost_per_account']:.4f}, at 0.5: {b['at_default_0.5']['cost_per_account']:.4f})")


if __name__ == "__main__":
    main()
