"""Split / cleaning checks on the real dataset."""
import pandas as pd
import pytest

from src.data_processing import clean, load_and_split_data

DATA = "data/raw/UCI_Credit_Card.csv"


@pytest.fixture(scope="module")
def split():
    return load_and_split_data(DATA)


def test_sizes_and_disjoint(split):
    X_tr, X_va, X_te, *_ = split
    assert (len(X_tr), len(X_va), len(X_te)) == (18000, 6000, 6000)
    assert not (set(X_tr.index) & set(X_va.index)) and not (set(X_tr.index) & set(X_te.index)) \
        and not (set(X_va.index) & set(X_te.index))


def test_stratified(split):
    *_, facts = split
    rates = [facts["default_rate_train"], facts["default_rate_val"], facts["default_rate_test"]]
    assert max(rates) - min(rates) < 0.002


def test_cleaning_counts_and_no_deletion():
    df = pd.read_csv(DATA)
    out, counts = clean(df)
    assert len(out) == len(df) and counts["rows_deleted"] == 0
    assert (counts["education_0"], counts["education_5"], counts["education_6"], counts["marriage_0"]) == (14, 280, 51, 54)
    assert set(out["EDUCATION"]) <= {1, 2, 3, 4} and set(out["MARRIAGE"]) <= {1, 2, 3}


def test_split_is_deterministic():
    a = load_and_split_data(DATA)[2].index
    b = load_and_split_data(DATA)[2].index
    assert list(a) == list(b)
