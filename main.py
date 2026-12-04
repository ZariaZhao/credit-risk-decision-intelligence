"""Entry point: split -> baselines -> calibration. Threshold selection and final test are separate steps."""
import sys
from datetime import datetime, timezone
from pathlib import Path

from src.data_processing import load_and_split_data
from src.model_training import train_and_calibrate

DATA_PATH = "data/raw/UCI_Credit_Card.csv"
LOCK_PATH = Path("outputs/metrics/test_lock.json")


def main() -> None:
    if LOCK_PATH.exists():
        if "--new-experiment" not in sys.argv:
            sys.exit("ABORT: the test set has already been evaluated (outputs/metrics/test_lock.json). Retraining would "
                     "discard the locked results. To start a NEW experiment anyway: python main.py --new-experiment "
                     "(the old lock is archived and any later test result is flagged as NOT a clean holdout).")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
        LOCK_PATH.rename(LOCK_PATH.with_name(f"test_lock_archived_{stamp}.json"))
    try:
        X_train, X_val, _X_test, y_train, y_val, _y_test, facts = load_and_split_data(DATA_PATH)  # test stays locked
    except FileNotFoundError:
        print(f"Error: {DATA_PATH} not found.")
        return
    train_and_calibrate(X_train, y_train, X_val, y_val, facts, DATA_PATH)


if __name__ == "__main__":
    main()
