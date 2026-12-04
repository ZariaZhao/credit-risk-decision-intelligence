"""Toy-account tests for the hand-written functions (same 3 accounts as the Card B explanation)."""
import numpy as np

from src.threshold import choose_threshold, cost_at_threshold

P = np.array([0.10, 0.25, 0.60])   # accounts X, Y, Z
Y = np.array([0, 1, 1])
C_FP, C_FN = 1.0, 4.0


def test_cost_flag_all():          # t=0.05 flags X,Y,Z: X is a false positive -> 1
    assert cost_at_threshold(Y, P, 0.05, C_FP, C_FN) == 1.0


def test_cost_perfect():           # t=0.20 flags Y,Z: no errors -> 0
    assert cost_at_threshold(Y, P, 0.20, C_FP, C_FN) == 0.0


def test_cost_misses_a_defaulter():  # t=0.50 flags only Z: Y is a false negative -> 4
    assert cost_at_threshold(Y, P, 0.50, C_FP, C_FN) == 4.0


def test_equality_is_flagged():    # p == t counts as flagged
    assert cost_at_threshold(np.array([1]), np.array([0.3]), 0.3, C_FP, C_FN) == 0.0


def test_flag_nobody():            # t above every p: both defaulters missed -> 8
    assert cost_at_threshold(Y, P, 0.99, C_FP, C_FN) == 8.0


def test_choose_threshold_picks_minimum():
    t, c = choose_threshold(Y, P, C_FP, C_FN, np.array([0.05, 0.20, 0.50]))
    assert (t, c) == (0.20, 0.0)


def test_choose_threshold_tie_returns_first():
    y, p = np.array([0, 0]), np.array([0.3, 0.6])
    t, c = choose_threshold(y, p, C_FP, C_FN, np.array([0.7, 0.8, 0.9]))
    assert (t, c) == (0.7, 0.0)


def test_total_not_average():      # 2 identical false positives -> 2, not 1
    assert cost_at_threshold(np.array([0, 0]), np.array([0.9, 0.9]), 0.5, C_FP, C_FN) == 2.0


import pytest


@pytest.mark.parametrize("y,p", [
    (np.array([0, 1]), np.array([0.5])),            # length mismatch
    (np.array([]), np.array([])),                   # empty
    (np.array([0, 2]), np.array([0.1, 0.2])),       # y not 0/1
    (np.array([0, 1]), np.array([0.1, 1.2])),       # p outside [0, 1]
    (np.array([0, 1]), np.array([0.1, np.nan])),    # NaN in p
])
def test_bad_inputs_raise(y, p):
    with pytest.raises(ValueError):
        cost_at_threshold(y, p, 0.5, C_FP, C_FN)


def test_bad_costs_and_grid_raise():
    with pytest.raises(ValueError):
        cost_at_threshold(Y, P, 0.5, -1.0, C_FN)
    with pytest.raises(ValueError):
        choose_threshold(Y, P, C_FP, C_FN, np.array([]))
