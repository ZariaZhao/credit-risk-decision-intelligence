"""Decision-critical functions for cost-based thresholding.

Convention for BOTH functions
  - y_true: array of 0/1 (1 = account defaults)
  - p:      array of calibrated default probabilities in [0, 1], same length
  - an account is FLAGGED when p >= t   (equality counts as flagged)
  - FP = flagged and y_true == 0       -> costs c_fp each
  - FN = not flagged and y_true == 1   -> costs c_fn each
  - correct decisions (TP, TN) cost 0

Costs are ILLUSTRATIVE units supplied by the caller (see configs/costs.yaml).
"""
import numpy as np


def _validate_inputs(y_true: np.ndarray, p: np.ndarray, c_fp: float, c_fn: float) -> tuple[np.ndarray, np.ndarray]:
    """Check shapes, value ranges and costs; return clean numpy arrays. Raises ValueError on bad input."""
    y = np.asarray(y_true)
    prob = np.asarray(p, dtype=float)
    if y.ndim != 1 or prob.ndim != 1 or len(y) != len(prob):
        raise ValueError("y_true and p must be 1-D arrays of the same length")
    if len(y) == 0:
        raise ValueError("y_true and p must not be empty")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("y_true must contain only 0 and 1")
    if not np.isfinite(prob).all() or prob.min() < 0 or prob.max() > 1:
        raise ValueError("p must be finite probabilities in [0, 1]")
    if not (np.isfinite(c_fp) and np.isfinite(c_fn)) or c_fp < 0 or c_fn < 0:
        raise ValueError("c_fp and c_fn must be finite and non-negative")
    return y.astype(int), prob


def cost_at_threshold(y_true: np.ndarray, p: np.ndarray, t: float, c_fp: float, c_fn: float) -> float:
    """Return the TOTAL cost (not the average) c_fp*FP + c_fn*FN when flagging p >= t."""
    y, prob = _validate_inputs(y_true, p, c_fp, c_fn)
    if not np.isfinite(t):
        raise ValueError("threshold t must be finite")

    flagged = prob >= t                     # True = we flag the account as high risk
    # False positive: flagged, but the account did NOT default -> wasted action, costs c_fp
    n_fp = int(np.sum(flagged & (y == 0)))
    # False negative: not flagged, but the account DID default -> missed loss, costs c_fn
    n_fn = int(np.sum(~flagged & (y == 1)))
    # True positives and true negatives are correct decisions and cost nothing
    return float(c_fp * n_fp + c_fn * n_fn)


def choose_threshold(y_true: np.ndarray, p: np.ndarray, c_fp: float, c_fn: float,
                     grid: np.ndarray) -> tuple[float, float]:
    """Return (best_t, best_total_cost): the grid value with the lowest total cost.

    Ties: return the FIRST such value in the order of `grid` (grid is ascending).
    """
    y, prob = _validate_inputs(y_true, p, c_fp, c_fn)
    candidates = np.asarray(grid, dtype=float)
    if candidates.ndim != 1 or len(candidates) == 0 or not np.isfinite(candidates).all():
        raise ValueError("grid must be a non-empty 1-D array of finite thresholds")

    # Total cost of every candidate threshold, using the function above (one source of truth)
    costs = np.array([cost_at_threshold(y, prob, t, c_fp, c_fn) for t in candidates])
    # np.argmin returns the FIRST minimum, which implements the tie rule (lowest threshold first)
    best = int(np.argmin(costs))
    return float(candidates[best]), float(costs[best])
