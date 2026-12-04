# Exploratory Data Analysis — Findings & Decisions
**Dataset:** UCI Credit Card Default Dataset  
**Author:** Zaria  
**Purpose:** Document all findings from systematic data exploration before any modeling decisions are made.

---

## How to Read This Document

Each section follows the same structure:

```
Observation → Hypothesis → Validation → Decision
```

This mirrors how a professional analyst thinks: never clean data based on assumptions alone — always verify with the data first.

---

## 1. Basic Profile (Cell 1)

| Property | Value |
|---|---|
| Rows | 30,000 |
| Columns | 25 |
| Target variable | `default.payment.next.month` (binary) |
| Target default rate | 22.1% |

**First observation:** The dataset contains time-series payment data across 6 months (PAY, BILL_AMT, PAY_AMT fields), plus demographic information (SEX, EDUCATION, MARRIAGE, AGE) and a credit limit field (LIMIT_BAL).

**Immediate question raised:** `PAY_0` exists and `PAY_2` exists, but `PAY_1` is missing. This is investigated in Cell 5.

---

## 2. Data Types & Surface Missingness (Cell 2)

**Finding:** No null values detected across all 25 columns.

**Analyst note:** Zero nulls in a real-world financial dataset is unusual. This raises a hypothesis: *missing values may have been encoded as 0 or -1 rather than left as NaN.* This is investigated in Cell 6.

**Finding:** 13 columns stored as `float64` but contain only whole numbers (confirmed by modulo check).

| Affected Columns | Actual Content | Likely Cause |
|---|---|---|
| LIMIT_BAL, BILL_AMT1-6, PAY_AMT1-6 | Integer values | CSV export format |

**Decision:** No action needed for modeling. Document for awareness.

---

## 3. Value Range Audit — Categorical Fields (Cell 3)

### 3.1 EDUCATION

| Value | Count | Default Rate | Status |
|---|---|---|---|
| 0 | 14 | 0.0% | ⚠️ Undefined |
| 1 | 10,585 | 19.2% | ✅ Graduate school |
| 2 | 14,030 | 23.7% | ✅ University |
| 3 | 4,917 | 25.2% | ✅ High school |
| 4 | 123 | 5.7% | ✅ Others |
| 5 | 280 | 6.4% | ⚠️ Undefined |
| 6 | 51 | 15.7% | ⚠️ Undefined |

**Hypothesis:** Values 0, 5, 6 are undefined codes — either data entry errors or system defaults.

**Validation method:** Compare default rates of undefined codes against defined categories.

**Findings:**
- Value `0`: Only 14 rows, default rate 0.0%. A real education category cannot have zero defaults across 14 people. Almost certainly a data entry error.
- Value `5`: Default rate 6.4%, very close to category 4 (5.7%). Behaviorally similar.
- Value `6`: Only 51 rows. Default rate 15.7% appears different, but with n=51 this estimate is statistically unreliable (small sample instability).

**Decision:**
```
EDUCATION = 0       → Delete these 14 rows (anomalous, not a real category)
EDUCATION = 5, 6    → Recode to 4 (Others) — behaviorally similar, too few to model separately
```

---

### 3.2 MARRIAGE

| Value | Count | Default Rate | Status |
|---|---|---|---|
| 0 | 54 | 9.3% | ⚠️ Undefined |
| 1 | 13,659 | 23.5% | ✅ Married |
| 2 | 15,964 | 20.9% | ✅ Single |
| 3 | 323 | 26.0% | ✅ Others |

**Hypothesis:** Value `0` is an undefined code.

**Validation:** Default rate of 9.3% is substantially lower than all defined categories (20–26%). These rows behave differently from any legitimate category.

**Why delete rather than merge:**
- Merging into category 3 (26.0%) would combine people with 9.3% default rate into a group with 26.0% — introducing noise
- 54 rows = 0.18% of dataset; deletion has negligible impact on sample size

**Decision:**
```
MARRIAGE = 0    → Delete these 54 rows
```

---

### 3.3 PAY_0 to PAY_6 — Repayment Status Fields

**Key finding:** These fields contain values -2, -1, 0, 1, 2 ... 8.

The official data dictionary only defines -1 (pay duly) and 1–8 (months of delay). Values -2 and 0 are undocumented.

**Validation method:** Use default rates to infer behavioral meaning — fields with similar default rates likely represent similar business situations.

| PAY_0 Value | Count | Default Rate | Inferred Meaning |
|---|---|---|---|
| -2 | 2,759 | 13.2% | No consumption that month |
| -1 | 5,686 | 16.8% | Paid in full |
| 0 | 14,737 | 12.8% | Minimum/revolving payment |
| 1 | 3,688 | 34.0% | 1 month delay ← clear jump |
| 2 | 2,667 | 69.1% | 2 month delay |
| 3+ | — | 75–78% | Serious delay |

**Critical observation:** The default rate jumps from ~13–17% (values -2, -1, 0) to 34% (value 1). This means:
- Values -2, -1, 0 are behaviorally equivalent — all represent "no delay"
- The real boundary is between 0 and 1

**Modeling implication:** Treating PAY_0 as a pure numeric variable is incorrect. The model would interpret the jump from 0→1 as equal to the jump from -2→-1, which is not true. This field needs special handling in feature engineering.

**Decision:**
```
Do not treat PAY_0–PAY_6 as continuous numeric.
In feature engineering: group -2, -1, 0 together as "no delay"
and treat 1+ as "delay" with severity levels.
```

---

## 4. Value Range Audit — Numerical Fields (Cell 3)

### 4.1 BILL_AMT (Monthly Bill Amount)

**Finding:** All BILL_AMT fields contain negative values.

| Field | Negative Count |
|---|---|
| BILL_AMT1 | 590 rows |
| BILL_AMT2–6 | 655–688 rows each |

**Hypothesis:** Negative bill amounts represent credit balances — the customer overpaid in a previous month, so the bank owes them money.

**Validation:** If this is responsible financial behavior, customers with negative BILL_AMT1 should have lower default rates.

| Group | Count | Default Rate |
|---|---|---|
| Normal (BILL_AMT1 ≥ 0) | 29,410 | 22.2% |
| Negative (BILL_AMT1 < 0) | 590 | 18.5% |

**Result:** Confirmed. Negative bill customers default less often. This is real financial behavior, not a data error.

**Decision:**
```
Negative BILL_AMT values → Keep as-is
These are valid observations carrying meaningful signal.
Note for feature engineering: credit utilization ratio must handle
negative values gracefully (clip at 0 minimum).
```

---

### 4.2 PAY_AMT (Monthly Payment Amount) — Zero Values

**Finding:** Zero values increase as we go further back in time.

| Field | Zero Count |
|---|---|
| PAY_AMT1 (most recent) | 5,249 |
| PAY_AMT2 | 5,396 |
| PAY_AMT3 | 5,968 |
| PAY_AMT4 | 6,408 |
| PAY_AMT5 | 6,703 |
| PAY_AMT6 (oldest) | 7,173 |

**Hypothesis A:** Newer customers have no payment history for earlier months.  
**Hypothesis B:** Zero genuinely means no payment was made.

**Validation:** If A is true, when PAY_AMT6 = 0, BILL_AMT6 should also = 0 (no card activity at all).

| Condition | Count | Percentage |
|---|---|---|
| PAY_AMT6 = 0 total | 7,173 | 100% |
| → BILL_AMT6 also = 0 | 3,315 | 46.2% |
| → BILL_AMT6 ≠ 0 | 3,858 | 53.8% |

**Result:** Both hypotheses are partially true. About half are new customers (A), half genuinely did not pay (B). Zero values carry mixed meaning.

**Decision:**
```
PAY_AMT zero values → Keep, do not impute.
In feature engineering: use payment ratio (PAY_AMT / BILL_AMT)
rather than raw PAY_AMT to capture repayment behavior more accurately.
```

---

## 5. Missing PAY_1 Field (Cell 5)

**Finding:** PAY columns are: PAY_0, PAY_2, PAY_3, PAY_4, PAY_5, PAY_6. PAY_1 does not exist.

**Explanation:** This is a known documentation issue in the UCI dataset. The most recent month's repayment status was originally named PAY_1, then renamed to PAY_0 in a later version of the dataset, without renaming the subsequent fields. PAY_0 and PAY_2 are therefore consecutive months with no gap.

**Decision:** No action needed. Document for anyone reading the code.

---

## 6. Business Logic Consistency Checks (Cell 6)

### Check 1: "Paid in full" customers who paid nothing

**Logic:** If PAY_0 = -1 (paid in full), PAY_AMT1 should be > 0.

| Result | Count | Percentage |
|---|---|---|
| PAY_0 = -1, PAY_AMT1 > 0 (consistent) | 4,664 | 82.0% |
| PAY_0 = -1, PAY_AMT1 = 0 (contradiction) | 1,022 | 18.0% |

**Interpretation:** PAY_0 = -1 does not strictly mean "fully paid." It likely means "no overdue record reported" — a subtly different thing. The bank's reporting system may classify a customer as current even if they only paid the minimum or deferred via some arrangement.

**Implication:** PAY_0 should not be interpreted literally. Its predictive value comes from the delay pattern (1, 2, 3+), not from the precise meaning of -1 vs 0.

### Check 2: Credit Utilization Extremes

| Condition | Count |
|---|---|
| Utilization > 150% | 164 rows (0.5%) |
| Utilization < 0% (credit balance) | 590 rows (2.0%) |
| Utilization mean | 42.4% |
| Utilization max | 645.5% |

**Decision:**
```
Extreme utilization values → Keep rows, but cap the feature at 200%
during feature engineering to prevent extreme values distorting the model.
```

---

## Summary: Final Cleaning Decisions

| Action | Affected Rows | Reason |
|---|---|---|
| Delete EDUCATION = 0 | 14 rows | Zero default rate, almost certainly a data entry error |
| Delete MARRIAGE = 0 | 54 rows | Default rate inconsistent with all defined categories |
| Recode EDUCATION 5,6 → 4 | 331 rows | Behaviorally similar to Others; too few to model separately |
| Keep negative BILL_AMT | 590 rows | Confirmed as valid credit balance behavior |
| Keep PAY_AMT zeros | ~5,000–7,000 rows | Mixed meaning; handled in feature engineering |
| Keep utilization extremes | 164 rows | Cap at feature engineering stage, not removal |

**Rows after cleaning:** 29,932 (removed 68 rows, 0.23% of original dataset)

---

## Key Insights Carried Into Feature Engineering

These are not cleaning decisions — they are findings that will directly shape how new features are built in the next stage.

**1. PAY_0–PAY_6 need behavioral grouping, not numeric treatment**
The default rate jumps sharply between value 0 and value 1. These fields should be treated as ordinal with a meaningful threshold, not as continuous numbers.

**2. Credit utilization is a missing but powerful feature**
LIMIT_BAL and BILL_AMT exist separately, but their ratio (utilization rate) is one of the strongest predictors of default in credit scoring literature. It needs to be created explicitly.

**3. Payment trend matters more than individual monthly values**
BILL_AMT1–6 are highly correlated (same person's spending over time). Rather than using all six as separate features, a trend variable (is the bill growing or shrinking?) captures the same information more efficiently.

**4. Payment ratio captures repayment behavior better than raw PAY_AMT**
PAY_AMT = 0 is ambiguous (new customer vs. no payment). PAY_AMT / BILL_AMT (what fraction of the bill was paid?) is a cleaner signal.

---

*This document was generated from `notebooks/00_data_exploration.ipynb`.*  
*Next step: `notebooks/01_feature_engineering.ipynb`*