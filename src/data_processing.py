"""Load, clean and split the UCI credit-card data (60/20/20, stratified, fixed seed)."""
from typing import Dict, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

TARGET = "target"
EDU_OTHERS, MARRIAGE_OTHERS = 4, 3


def clean(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Recode undocumented codes to 'Others'; no rows are deleted. Returns (df, rows affected per rule).

    Documented codes: EDUCATION 1-4, MARRIAGE 1-3. Codes 0/5/6 (EDUCATION) and 0 (MARRIAGE)
    are undocumented, so they are mapped to the 'Others' category and counted.
    """
    df = df.copy()
    edu_bad = df["EDUCATION"].isin([0, 5, 6])
    mar_bad = df["MARRIAGE"] == 0
    counts = {
        "education_0": int((df["EDUCATION"] == 0).sum()),
        "education_5": int((df["EDUCATION"] == 5).sum()),
        "education_6": int((df["EDUCATION"] == 6).sum()),
        "marriage_0": int(mar_bad.sum()),
        "rows_with_any_recode": int((edu_bad | mar_bad).sum()),
        "rows_deleted": 0,
    }
    df.loc[edu_bad, "EDUCATION"] = EDU_OTHERS
    df.loc[mar_bad, "MARRIAGE"] = MARRIAGE_OTHERS
    return df, counts


def load_and_split_data(filepath: str, seed: int = 42):
    """Return X_train, X_val, X_test, y_train, y_val, y_test and a dict of data facts.

    Split happens BEFORE anything is fitted. The test set must only be used by the final
    evaluation step (hard rule 3).
    """
    df = pd.read_csv(filepath)
    df = df.rename(columns={"default.payment.next.month": TARGET}).drop(columns=["ID"], errors="ignore")
    df, counts = clean(df)

    X, y = df.drop(columns=[TARGET]), df[TARGET]
    # 20% test first, then 25% of the remaining 80% = 20% validation.
    X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(X_tmp, y_tmp, test_size=0.25, random_state=seed, stratify=y_tmp)

    facts = {
        "n_rows": int(len(df)),
        "cleaning_rows_affected": counts,
        "n_train": int(len(X_train)), "n_val": int(len(X_val)), "n_test": int(len(X_test)),
        "default_rate_train": float(y_train.mean()),
        "default_rate_val": float(y_val.mean()),
        "default_rate_test": float(y_test.mean()),
        "seed": seed,
    }
    print(f"Data loaded: {len(df)} rows -> train {len(X_train)} / val {len(X_val)} / test {len(X_test)} (test locked)")
    return X_train, X_val, X_test, y_train, y_val, y_test, facts
