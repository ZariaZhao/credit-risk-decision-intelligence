"""Choose a cost-based threshold on VALIDATION scores (uses the hand-written functions in src.threshold)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src import threshold
from src.metrics_io import METRICS_PATH, provenance, update_metrics

SCORES = Path("outputs/predictions/val_scores.csv")


def _stats(y: np.ndarray, p: np.ndarray, t: float, c_fp: float, c_fn: float) -> dict:
    """Cost and confusion counts at threshold t (flag when p >= t)."""
    flag = p >= t
    tp, fp = int((flag & (y == 1)).sum()), int((flag & (y == 0)).sum())
    fn = int((~flag & (y == 1)).sum())
    total = threshold.cost_at_threshold(y, p, t, c_fp, c_fn)
    return {"threshold": float(t), "total_cost": float(total), "cost_per_account": float(total / len(y)),
            "flagged_share": float(flag.mean()), "precision": tp / max(tp + fp, 1),
            "recall": tp / max(tp + fn, 1), "false_positives": fp, "false_negatives": fn}


def run(metrics_path: Path = METRICS_PATH) -> dict:
    """Report theoretical t*, validation-chosen t, a bootstrap range, and the cost-ratio sensitivity."""
    costs, cfg = yaml.safe_load(open("configs/costs.yaml", encoding="utf-8")), yaml.safe_load(open("configs/model.yaml", encoding="utf-8"))
    df = pd.read_csv(SCORES, index_col=0)
    y, p = df["y_true"].to_numpy(), df["p_final"].to_numpy()
    g = cfg["threshold_grid"]
    grid = np.round(np.arange(g["start"], g["stop"] + g["step"] / 2, g["step"]), 4)
    c_fp = costs["base"]["c_fp"]

    def one_ratio(ratio: float) -> dict:
        c_fn = ratio * c_fp
        t_star = c_fp / (c_fp + c_fn)                      # theoretical: needs calibrated p, fixed costs
        best_t, best_cost = threshold.choose_threshold(y, p, c_fp, c_fn, grid)
        return {"c_fp": c_fp, "c_fn": c_fn, "theoretical_t_star": float(t_star),
                "validation_chosen_t": float(best_t),
                "at_validation_chosen": _stats(y, p, best_t, c_fp, c_fn),
                "at_theoretical_t_star": _stats(y, p, t_star, c_fp, c_fn),
                "at_default_0.5": _stats(y, p, 0.5, c_fp, c_fn),
                "flag_nobody_cost": float(c_fn * (y == 1).sum()),
                "flag_everyone_cost": float(c_fp * (y == 0).sum())}

    base_ratio = costs["base"]["c_fn"] / c_fp
    base = one_ratio(base_ratio)
    sens = {f"{r}:1": one_ratio(r) for r in costs["sensitivity_ratios_fn_to_fp"]}

    # Bootstrap: how stable is the validation-chosen threshold under resampling? (base costs)
    rng, n = np.random.default_rng(cfg["seed"]), len(y)
    boots = []
    for _ in range(cfg["threshold_bootstrap"]["n_resamples"]):
        idx = rng.integers(0, n, n)
        boots.append(threshold.choose_threshold(y[idx], p[idx], c_fp, costs["base"]["c_fn"], grid)[0])
    boot = {"p05": float(np.percentile(boots, 5)), "p50": float(np.percentile(boots, 50)),
            "p95": float(np.percentile(boots, 95)), "n_resamples": len(boots)}

    # Cost curves per ratio (figure)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for r in costs["sensitivity_ratios_fn_to_fp"]:
        ax.plot(grid, [threshold.cost_at_threshold(y, p, t, c_fp, r * c_fp) / n for t in grid], label=f"C_FN:C_FP = {r}:1")
    ax.set(xlabel="threshold", ylabel="mean cost per account (illustrative units)",
           title="Validation cost curves (ILLUSTRATIVE costs)")
    ax.legend()
    FIG = Path("outputs/figures/threshold_cost_curves_val.png")
    fig.savefig(FIG, dpi=150, bbox_inches="tight")
    plt.close(fig)

    result = {"label": costs["label"], "unit": costs["unit"], "n_val": int(n),
              "base": base, "bootstrap_chosen_threshold_base": boot, "sensitivity": sens,
              "notes": ["Cost at the validation-chosen threshold is in-sample on validation (optimistic).",
                        "Theoretical t* assumes calibrated probabilities, fixed per-error costs and a binary decision.",
                        "Agreement between t* and the chosen threshold does not validate the cost assumptions."]}
    prov = provenance({"val_scores": SCORES, "costs_yaml": Path("configs/costs.yaml")}, cfg["seed"],
                      {"costs.yaml": costs, "model.yaml": cfg})
    update_metrics("threshold_val", result, prov, path=metrics_path)
    return result


if __name__ == "__main__":
    r = run()
    b = r["base"]
    print(f"base t*={b['theoretical_t_star']:.3f}  validation-chosen={b['validation_chosen_t']:.2f}  "
          f"bootstrap 5-95%: {r['bootstrap_chosen_threshold_base']['p05']:.2f}-{r['bootstrap_chosen_threshold_base']['p95']:.2f}")
