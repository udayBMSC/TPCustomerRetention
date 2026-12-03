"""Part B -- Churn prediction you can trust.

Run from the repository root (after Part A):
    python src/part_b_churn.py

Reads data/clean/subscribers.csv and data/clean/recharges.csv (from Part A).
"""
import sys
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import CATEGORICAL, LEAKY, NUMERIC, TARGET, load_model_table  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean"
SEED = 42
COST_FN = 1200   # missed churner: subscriber leaves and we did nothing (lost revenue)
COST_FP = 300    # needless offer: retention deal given to someone who would have stayed


def check(name, ours, ref, tol=None):
    """Print PASS/FAIL for a reference checkpoint (exact, or within tol)."""
    ok = ours == ref if tol is None else abs(ours - ref) <= tol
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: ours {ours} | reference {ref}{'' if tol is None else f' ± {tol}'}")
    return ok


def make_preprocessor(numeric, categorical) -> ColumnTransformer:
    """Median-impute + scale numeric columns; most-frequent-impute + one-hot encode categorical columns."""
    num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("num", num, numeric), ("cat", cat, categorical)])


def make_pipe(model, numeric=NUMERIC, categorical=CATEGORICAL) -> Pipeline:
    """Preprocessor + model in one pipeline: fitting it fits the preprocessor on the same (training) rows only."""
    return Pipeline([("prep", make_preprocessor(numeric, categorical)), ("model", model)])


# ---------------------------------------------------------------------------------------------- task 1
def task1_frame(df: pd.DataFrame) -> None:
    """B1 -- the target, its type, the error costs and the class balance."""
    print("## B1. Frame the problem\n")
    print(f"target column: {TARGET!r}, values: {sorted(df[TARGET].unique().tolist())} -> binary category")
    print(f"cost of a missed churner (FN): INR {COST_FN:,}; cost of a needless offer (FP): INR {COST_FP:,}\n")
    n, n_churn = len(df), int(df[TARGET].sum())
    pct = round(100 * n_churn / n, 2)
    print(f"stayed (0): {n - n_churn:,}   churned (1): {n_churn:,}   -> {n_churn} of {n:,} churned ({pct}%)")
    check("class balance", (n_churn, n, pct), (514, 2400, 21.42))


# ---------------------------------------------------------------------------------------------- task 2
def task2a_table(df: pd.DataFrame) -> None:
    """B2(a) -- the modelling table: 12 numeric + 4 categorical features."""
    print("\n## B2(a). Modelling table\n")
    print(f"rows: {len(df):,}; numeric features: {len(NUMERIC)}; categorical features: {len(CATEGORICAL)}")
    print(df[["n_success_6m", "n_failed_6m", "recency_days"]].describe().round(2).to_string())
    n_missing = int(df["recency_days"].isna().sum())
    print(f"\nrecency_days missing (no successful recharge): {n_missing}")
    print(f"subscribers with no recharge rows at all (0 success, 0 failed): "
          f"{int(((df['n_success_6m'] == 0) & (df['n_failed_6m'] == 0)).sum())}")
    check("recency_days missing", n_missing, 76)
    check("feature counts (numeric, categorical)", (len(NUMERIC), len(CATEGORICAL)), (12, 4))


def task2b_split(df: pd.DataFrame):
    """B2(b) -- 60 / 20 / 20 stratified split: test first, then train / validation from the rest."""
    print("\n## B2(b). Three-way split\n")
    rest, test = train_test_split(df, test_size=0.2, stratify=df[TARGET], random_state=SEED)
    train, val = train_test_split(rest, test_size=0.25, stratify=rest[TARGET], random_state=SEED)
    sizes = pd.DataFrame([(name, len(d), int(d[TARGET].sum()), round(100 * d[TARGET].mean(), 2))
                          for name, d in (("train", train), ("validation", val), ("test", test))],
                         columns=["set", "rows", "churners", "churn %"])
    print(sizes.to_string(index=False))
    check("rows train/val/test", tuple(sizes["rows"]), (1440, 480, 480))
    check("churners train/val/test", tuple(sizes["churners"]), (308, 103, 103))
    return train, val, test


def task2c_leakage(train: pd.DataFrame, val: pd.DataFrame) -> None:
    """B2(c) -- the same random forest with and without the two leakage columns, scored on validation."""
    print("\n## B2(c). Leakage experiment (validation set)\n")
    print(f"columns not known at prediction time: {LEAKY}")
    runs = {
        "with leakage columns": (NUMERIC + ["next_cycle_recharge_inr"], CATEGORICAL + ["closure_request_logged"]),
        "without (honest features)": (NUMERIC, CATEGORICAL),
    }
    rows = []
    for name, (num, cat) in runs.items():
        pipe = make_pipe(RandomForestClassifier(n_estimators=100, random_state=SEED), num, cat)
        pipe.fit(train[num + cat], train[TARGET])            # blanks in next_cycle_recharge_inr -> median imputer
        pred = pipe.predict(val[num + cat])
        rows.append((name, round(accuracy_score(val[TARGET], pred), 3), round(f1_score(val[TARGET], pred), 3)))
    res = pd.DataFrame(rows, columns=["random forest", "val accuracy", "val churn F1"])
    print(res.to_string(index=False))
    check("leaky accuracy", rows[0][1], 0.983, 0.03)
    check("leaky F1", rows[0][2], 0.961, 0.03)
    check("honest accuracy", rows[1][1], 0.82, 0.03)
    check("honest F1", rows[1][2], 0.51, 0.03)


def main() -> None:
    df = load_model_table(CLEAN)
    task1_frame(df)
    task2a_table(df)
    train, val, test = task2b_split(df)
    task2c_leakage(train, val)


if __name__ == "__main__":
    main()