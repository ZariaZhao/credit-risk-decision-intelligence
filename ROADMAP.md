# Project Roadmap — Explainable Credit Risk MLE

Track optimization progress across all phases.  
**Started:** April 2026 | **Target:** July 2026

---

## ✅ Phase 1: Data Understanding & Cleaning
> `notebooks/00_data_exploration.ipynb` + `notebooks/00_data_exploration_findings.md`

- [x] Cell 1 — Basic profile (shape, column names, dtypes)
- [x] Cell 2 — Missing values & type audit
- [x] Cell 3 — Value range audit (categorical + numerical)
- [x] Cell 4 — Hypothesis validation (EDUCATION, MARRIAGE, BILL_AMT, PAY_AMT)
- [x] Cell 5 — PAY field investigation (missing PAY_1, semantic meaning of -2/-1/0)
- [x] Cell 6 — Business logic consistency checks
- [x] Cell 7 — Cleaning code (delete 68 rows, recode EDUCATION 5,6→4)
- [ ] Copy Cell 7 cleaning logic into `src/data_processing.py`

---

## 🔲 Phase 2: Feature Engineering
> New file: `notebooks/01_feature_engineering.ipynb`  
> Update: `src/data_processing.py`

**Why:** Current model uses only raw fields. These derived features carry stronger business signal.

- [ ] Credit utilization rate — `BILL_AMT1 / LIMIT_BAL` (clip at 0 min, 2.0 max)
- [ ] Bill trend — `BILL_AMT1 - BILL_AMT6` (is debt growing or shrinking?)
- [ ] Payment ratio — `PAY_AMT1 / (BILL_AMT1 + 1)` (what fraction was repaid?)
- [ ] Consecutive delays — count of months where PAY > 0 across PAY_0 to PAY_6
- [ ] PAY field re-encoding — group {-2, -1, 0} as "no delay", treat 1+ as severity levels
- [ ] Validate each feature: plot default rate by feature bucket before adding to model

---

## 🔲 Phase 3: Model Evaluation Rebuild
> New file: `notebooks/02_model_evaluation.ipynb`  
> Update: `src/model_training.py`

**Why:** Current metric is Accuracy (82.3%, hardcoded). This is misleading for imbalanced data.

- [x] Replace Accuracy with PR-AUC / Brier / log-loss as primary metrics (Card B; see README results)
- [x] Add calibration curve and compare sigmoid vs isotonic (Card B)
- [x] Threshold analysis on validation with ILLUSTRATIVE costs (Card B; the dollar figures below were an unvalidated sketch and are superseded)
  - Rejecting a good customer = lost profit (~$500)
  - Approving a bad customer = loan loss (~$3,000)
  - (superseded) Back-of-envelope 500/(500+3000) ≈ 0.14 is the 6:1 case of the sensitivity table, not a validated optimum
- [ ] Compare model performance before vs. after feature engineering
- [x] Remove hardcoded `MODEL_ACCURACY = "82.3%"` from `app.py` → read from metrics.json (Task A)

---

## 🔲 Phase 4: Explainability & Fairness Deepening
> Update: `src/explainability.py`, `src/fairness_audit.py`, `app.py`

**Why:** Current SHAP is basic (summary + waterfall). Gender impact is hardcoded.

- [ ] Add SHAP Dependence Plot — does utilization rate have a linear or threshold effect?
- [ ] Add SHAP interaction plot — PAY_0 × LIMIT_BAL combined effect
- [ ] Fix `CURRENT_GENDER_IMPACT = 0.0209` — replace with dynamic calculation at runtime
- [ ] Update Streamlit fairness section to pull live SHAP-based gender impact
- [ ] Add Precision-Recall curve to Streamlit dashboard
- [ ] Add threshold slider to Streamlit — let user adjust and see business cost impact

---

## 🔲 Phase 5: Packaging & Storytelling
> Update: `README.md`  
> New file: `docs/interview_talking_points.md`

**Why:** Technical work needs narrative packaging to stand out in job applications.

- [ ] Rewrite README.md with full project story
  - Business problem → approach → key findings → results
  - Add architecture diagram
  - Add screenshots of Streamlit dashboard
- [ ] Write interview talking points (2-min verbal story)
- [ ] Update resume bullet points with quantified outcomes
- [ ] Push all changes to GitHub with clean commit history

---

## File Structure (Target State)

```
explainable-credit-risk-mle/
├── data/
│   ├── raw/UCI_Credit_Card.csv
│   └── processed/             ← cleaned data saved here after Phase 1
├── models/
│   └── xgb_baseline.joblib
├── notebooks/
│   ├── 00_data_exploration.ipynb
│   ├── 00_data_exploration_findings.md
│   ├── 01_feature_engineering.ipynb          ← Phase 2
│   ├── 01_feature_engineering_findings.md    ← Phase 2
│   └── 02_model_evaluation.ipynb             ← Phase 3
├── outputs/
│   ├── shap_summary.png
│   ├── shap_waterfall_high_risk.png
│   └── shap_interactive.html
├── src/
│   ├── data_processing.py     ← update with Cell 7 cleaning
│   ├── model_training.py      ← update Phase 3
│   ├── explainability.py      ← update Phase 4
│   └── fairness_audit.py      ← update Phase 4
├── docs/
│   └── interview_talking_points.md           ← Phase 5
├── app.py                     ← update Phase 4
├── main.py
├── README.md                  ← rewrite Phase 5
├── ROADMAP.md                 ← this file
└── DOCKERFILE
```

---

## Progress Summary

| Phase | Status | Est. Time |
|---|---|---|
| 1 — Data Understanding & Cleaning | ✅ Done | — |
| 2 — Feature Engineering | 🔲 Not started | 2–3 hrs |
| 3 — Model Evaluation Rebuild | 🔲 Not started | 2–3 hrs |
| 4 — Explainability & Fairness | 🔲 Not started | 2–3 hrs |
| 5 — Packaging & Storytelling | 🔲 Not started | 2–3 hrs |

**Total remaining: ~8–12 hours**
