"""Train baselines on the training split, compare on validation, calibrate without leakage."""
from pathlib import Path
from typing import Dict, List

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.metrics_io import METRICS_PATH, provenance, update_metrics

CATEGORICAL = ["SEX", "EDUCATION", "MARRIAGE"]
FIG_DIR, PRED_DIR, MODEL_DIR = Path("outputs/figures"), Path("outputs/predictions"), Path("models")
XGB_PATH, CALIBRATED_PATH = MODEL_DIR / "xgb_baseline.joblib", MODEL_DIR / "calibrated_model.joblib"


def build_pipeline(categorical: List[str], numerical: List[str], classifier) -> Pipeline:
    """Preprocessing (impute + scale numerics, one-hot categoricals) followed by `classifier`."""
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    cat = Pipeline([("imputer", SimpleImputer(strategy="constant", fill_value=-1)),
                    ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    pre = ColumnTransformer([("num", numeric, numerical), ("cat", cat, categorical)])
    return Pipeline([("preprocessor", pre), ("classifier", classifier)])


def make_xgb(seed: int) -> XGBClassifier:
    """Same hyper-parameters as the original baseline (no tuning in this card)."""
    return XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=5,
                         eval_metric="logloss", random_state=seed)


def score_metrics(y: pd.Series, p: np.ndarray) -> Dict[str, float]:
    """Ranking (ROC-AUC, PR-AUC) and probability-quality (Brier, log-loss) metrics."""
    return {"roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
            "brier": float(brier_score_loss(y, p)), "log_loss": float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)))}


def train_and_calibrate(X_train, y_train, X_val, y_val, data_facts: Dict, data_path: str) -> None:
    """Fit on train only; select/calibrate using validation only. The test set is never touched here."""
    cfg = yaml.safe_load(open("configs/model.yaml", encoding="utf-8"))
    seed, folds = cfg["seed"], cfg["calibration_cv_folds"]
    num = [c for c in X_train.columns if c not in CATEGORICAL]
    for d in (FIG_DIR, PRED_DIR, MODEL_DIR):
        d.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.unlink(missing_ok=True)   # new training run => downstream metrics would be stale

    # 1) Baselines fitted on TRAIN, compared on VALIDATION
    candidates = {
        "dummy_prior": DummyClassifier(strategy="prior"),
        "logistic": LogisticRegression(max_iter=1000),
        "xgboost": make_xgb(seed),
    }
    fitted, val_scores = {}, {}
    for name, clf in candidates.items():
        pipe = build_pipeline(CATEGORICAL, num, clf).fit(X_train, y_train)
        fitted[name] = pipe
        val_scores[name] = score_metrics(y_val, pipe.predict_proba(X_val)[:, 1])
        print(f"  {name:12s} val ROC-AUC {val_scores[name]['roc_auc']:.4f}  Brier {val_scores[name]['brier']:.4f}")
    # Pre-declared rule: best validation ROC-AUC among the two real models.
    best = max(["logistic", "xgboost"], key=lambda n: val_scores[n]["roc_auc"])

    # 2) Leakage-safe calibration: the calibrator is fitted by 5-fold cross-fitting INSIDE the
    #    training set (each calibrator sees only held-out-fold predictions from train rows).
    #    Validation data is used only to compare the resulting models, never to fit them.
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    models = {"uncalibrated": fitted[best]}
    for method in ("sigmoid", "isotonic"):
        cal = CalibratedClassifierCV(estimator=clone(fitted[best]), method=method, cv=cv)
        models[method] = cal.fit(X_train, y_train)
    probs = {k: m.predict_proba(X_val)[:, 1] for k, m in models.items()}
    cal_scores = {k: score_metrics(y_val, p) for k, p in probs.items()}
    chosen = min(cal_scores, key=lambda k: cal_scores[k]["brier"])   # pre-declared: lowest validation Brier
    for k in cal_scores:
        print(f"  calib {k:12s} val Brier {cal_scores[k]['brier']:.5f}  log-loss {cal_scores[k]['log_loss']:.4f}"
              f"  ROC-AUC {cal_scores[k]['roc_auc']:.4f}")

    # 3) Reliability curves (validation, 10 quantile bins) + figure
    reliability, fig, ax = {}, *plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", label="perfect calibration")
    for k, p in probs.items():
        frac, mean_p = calibration_curve(y_val, p, n_bins=10, strategy="quantile")
        reliability[k] = {"mean_predicted": mean_p.tolist(), "fraction_defaulted": frac.tolist()}
        ax.plot(mean_p, frac, marker="o", label=k)
    ax.set(xlabel="mean predicted probability", ylabel="observed default rate",
           title=f"Reliability on validation set (n={len(y_val)})")
    ax.legend()
    fig.savefig(FIG_DIR / "reliability_val.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 4) Save artefacts. xgb_baseline.joblib (train-fitted XGBoost pipeline) is what SHAP explains.
    joblib.dump(fitted["xgboost"], XGB_PATH)
    joblib.dump(models[chosen], CALIBRATED_PATH)
    pd.DataFrame({"y_true": y_val.to_numpy(), "p_raw": probs["uncalibrated"], "p_final": probs[chosen]},
                 index=y_val.index).to_csv(PRED_DIR / "val_scores.csv")

    prov = provenance({"data": Path(data_path), "xgb_model": XGB_PATH, "calibrated_model": CALIBRATED_PATH},
                      seed, {"model.yaml": cfg})
    update_metrics("data", data_facts, prov)
    update_metrics("baselines_val", {"scores": val_scores, "selected_model": best,
                                     "selection_rule": "highest validation ROC-AUC among logistic/xgboost"}, prov)
    update_metrics("calibration_val", {"scores": cal_scores, "reliability_10_quantile_bins": reliability,
                                       "chosen": chosen, "chosen_rule": "lowest validation Brier",
                                       "method": f"{folds}-fold cross-fitting inside the training set"}, prov)
    print(f"Selected model: {best}; calibration chosen: {chosen}")
