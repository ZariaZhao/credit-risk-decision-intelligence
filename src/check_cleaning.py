"""Sensitivity check: does dropping EDUCATION=0 / MARRIAGE=0 rows from TRAINING change validation results?

Same split and the same validation rows for both options; only the training rows differ.
Writes outputs/metrics/cleaning_check.json.
"""
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

from src.data_processing import load_and_split_data
from src.model_training import CATEGORICAL, build_pipeline, make_xgb

DATA = "data/raw/UCI_Credit_Card.csv"


def main() -> None:
    raw = pd.read_csv(DATA)
    X_train, X_val, _, y_train, y_val, _, _ = load_and_split_data(DATA)
    num = [c for c in X_train.columns if c not in CATEGORICAL]
    raw_train = raw.loc[X_train.index]                       # original (un-recoded) codes for the train rows
    keep = ~((raw_train.EDUCATION == 0) | (raw_train.MARRIAGE == 0))
    out = {}
    for name, mask in (("recode_keep_all_train_rows", pd.Series(True, index=X_train.index)),
                       ("drop_edu0_and_marriage0_from_train", keep)):
        pipe = build_pipeline(CATEGORICAL, num, make_xgb(42)).fit(X_train[mask.values], y_train[mask.values])
        p = pipe.predict_proba(X_val)[:, 1]
        out[name] = {"n_train": int(mask.sum()), "n_val": int(len(y_val)),
                     "val_roc_auc": float(roc_auc_score(y_val, p)), "val_brier": float(brier_score_loss(y_val, p))}
    Path("outputs/metrics/cleaning_check.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
