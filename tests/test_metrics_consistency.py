"""Shipped metrics must belong to the shipped model/data files and respect the test-set lock."""
import json
from pathlib import Path

from src.metrics_io import sha256_file

M = json.load(open("outputs/metrics/metrics.json", encoding="utf-8"))


def test_hashes_match_files_on_disk():
    rec = M["calibration_val"]["provenance"]["file_sha256"]
    assert rec["data"] == sha256_file(Path("data/raw/UCI_Credit_Card.csv"))
    assert rec["xgb_model"] == sha256_file(Path("models/xgb_baseline.joblib"))
    assert rec["calibrated_model"] == sha256_file(Path("models/calibrated_model.joblib"))


def test_threshold_inputs_match():
    rec = M["threshold_val"]["provenance"]["file_sha256"]
    assert rec["val_scores"] == sha256_file(Path("outputs/predictions/val_scores.csv"))
    assert rec["costs_yaml"] == sha256_file(Path("configs/costs.yaml"))


def test_lock_matches_and_test_evaluated_once():
    lock = json.load(open("outputs/metrics/test_lock.json", encoding="utf-8"))
    assert lock["file_sha256"]["calibrated_model"] == sha256_file(Path("models/calibrated_model.joblib"))
    assert lock["file_sha256"]["costs_yaml"] == sha256_file(Path("configs/costs.yaml"))
    assert M["test_final"]["evaluated_once"] is True
    assert lock["thresholds_chosen_on_validation"]["base"]["validation_chosen_t"] == \
        M["test_final"]["scenarios"]["base"]["validation_chosen_t"]   # nothing re-tuned after the test


def test_costs_are_labelled_illustrative():
    assert "ILLUSTRATIVE" in M["threshold_val"]["label"]
