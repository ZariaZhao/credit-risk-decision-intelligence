"""Descriptive fairness monitoring by SEX at the validation-selected threshold (not a compliance test)."""
import json
from typing import Dict

import joblib
import pandas as pd
from fairlearn.metrics import MetricFrame, count, false_negative_rate, false_positive_rate, selection_rate
from sklearn.metrics import precision_score, recall_score

from src.data_processing import load_and_split_data
from src.metrics_io import METRICS_PATH, provenance, update_metrics
from src.model_training import CALIBRATED_PATH


def fairness_table(y_true: pd.Series, flagged: pd.Series, sex: pd.Series) -> Dict:
    """Group metrics by SEX with group sizes, plus max between-group differences. Point estimates only."""
    mf = MetricFrame(
        metrics={"count": count, "selection_rate": selection_rate, "false_positive_rate": false_positive_rate,
                 "false_negative_rate": false_negative_rate, "recall": recall_score,
                 "precision": lambda y, p: precision_score(y, p, zero_division=0)},
        y_true=y_true, y_pred=flagged, sensitive_features=sex.map({1: "Male", 2: "Female"}))
    return {"by_group": json.loads(mf.by_group.to_json(orient="index")),
            "max_difference": json.loads(mf.difference().to_json())}


def run_audit(data_path: str = "data/raw/UCI_Credit_Card.csv") -> Dict:
    """Validation-set monitoring table at the base-scenario threshold from metrics.json."""
    metrics = json.load(open(METRICS_PATH, encoding="utf-8"))
    t = metrics["threshold_val"]["base"]["validation_chosen_t"]      # run threshold_selection first
    _, X_val, _, _, y_val, _, _ = load_and_split_data(data_path)     # validation split; test stays locked
    p = joblib.load(CALIBRATED_PATH).predict_proba(X_val)[:, 1]
    table = fairness_table(y_val, pd.Series(p >= t, index=y_val.index), X_val["SEX"])
    print(f"FAIRNESS MONITORING (validation, threshold {t:.2f}, illustrative costs)")
    print(pd.DataFrame(table["by_group"]).T.round(3).to_string())
    print("Max between-group differences:", {k: round(v, 3) for k, v in table["max_difference"].items()})
    print("Descriptive point estimates from one split; no confidence intervals; not a compliance conclusion.")
    update_metrics("fairness_val", {**table, "threshold": t, "split": "validation"},
                   provenance({"calibrated_model": CALIBRATED_PATH}, 42, {"threshold": t}))
    return table


if __name__ == "__main__":
    run_audit()
