"""Part B -- Churn prediction you can trust.

Run from the repository root (after Part A):
    python src/part_b_churn.py

Reads  data/clean/subscribers.csv and data/clean/recharges.csv (from Part A).
Writes outputs/churn_model.joblib, outputs/churn_model_meta.json and outputs/test_scores.csv.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np         


import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score   # replaces the old metrics line
from sklearn.tree import DecisionTreeClassifier
sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import CATEGORICAL, LEAKY, NUMERIC, TARGET, load_model_table  # noqa: E402
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split   # replaces the old model_selection line
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean"
OUT = ROOT / "outputs"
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

# ---------------------------------------------------------------------------------------------- task 3
def task3_preprocess(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame, df: pd.DataFrame) -> ColumnTransformer:
    """B3 -- fit the ColumnTransformer on the training rows only and report what it learned."""
    print("\n## B3. Preprocessing fitted on training rows only\n")
    features = NUMERIC + CATEGORICAL
    prep = make_preprocessor(NUMERIC, CATEGORICAL).fit(train[features])      # train rows only

    names = prep.get_feature_names_out()
    num_steps = prep.named_transformers_["num"].named_steps
    onehot = prep.named_transformers_["cat"].named_steps["onehot"]
    median_age = float(num_steps["impute"].statistics_[NUMERIC.index("age")])
    scaler_mean_tenure = float(num_steps["scale"].mean_[NUMERIC.index("tenure_months")])
    full_mean_tenure = float(df["tenure_months"].mean())

    print(f"output columns: {len(names)}  "
          f"(= {len(NUMERIC)} numeric + one-hot: "
          + ", ".join(f"{c} {len(cats)}" for c, cats in zip(CATEGORICAL, onehot.categories_)) + ")")
    print(f"median age learned by the imputer: {median_age}")
    print(f"mean tenure_months learned by the scaler (train): {scaler_mean_tenure:.2f}")
    print(f"mean tenure_months on the full data (all 2,400):  {full_mean_tenure:.2f}")

    # confirm in code: no missing value remains after the transform, on every set
    for name, part in (("train", train), ("validation", val), ("test", test)):
        Z = prep.transform(part[features])
        Z = Z.toarray() if hasattr(Z, "toarray") else np.asarray(Z, dtype=float)
        n_nan = int(np.isnan(Z).sum())
        print(f"missing values after transform ({name}, {Z.shape[0]} x {Z.shape[1]}): {n_nan}")
        assert n_nan == 0, f"missing values remain in {name} after preprocessing"

    check("output columns", len(names), 31)
    check("learned median age", median_age, 38.0)
    check("scaler mean tenure (train)", round(scaler_mean_tenure, 2), 22.65, 0.01)
    check("full-data mean tenure", round(full_mean_tenure, 2), 22.46, 0.01)
    return prep

# ---------------------------------------------------------------------------------------------- task 4
def churn_metrics(y_true, y_pred) -> dict:
    """Accuracy plus precision, recall and F1 of the churn class (1)."""
    return {"accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0)}


def task4_baselines(train: pd.DataFrame, val: pd.DataFrame) -> None:
    """B4 -- majority baseline, logistic regression, unrestricted tree and forest, then a tree depth sweep."""
    print("\n## B4. Baseline, simple models, overfitting (validation set)\n")
    features = NUMERIC + CATEGORICAL
    Xtr, ytr, Xva, yva = train[features], train[TARGET], val[features], val[TARGET]

    models = {
        "majority class (always stays)": DummyClassifier(strategy="most_frequent"),
        "LogisticRegression(max_iter=1000)": LogisticRegression(max_iter=1000),
        "DecisionTreeClassifier (unrestricted)": DecisionTreeClassifier(random_state=SEED),
        "RandomForestClassifier(n_estimators=100)": RandomForestClassifier(n_estimators=100, random_state=SEED),
    }
    rows, res = [], {}
    for name, model in models.items():
        pipe = make_pipe(model).fit(Xtr, ytr)
        train_acc = accuracy_score(ytr, pipe.predict(Xtr))
        m = churn_metrics(yva, pipe.predict(Xva))
        res[name] = (train_acc, m)
        rows.append((name, round(train_acc, 3), round(m["accuracy"], 3), round(m["precision"], 3),
                     round(m["recall"], 3), round(m["f1"], 3)))
    print(pd.DataFrame(rows, columns=["model", "train acc", "val acc", "val precision", "val recall", "val F1"])
          .to_string(index=False))

    base = res["majority class (always stays)"][1]
    check("baseline val accuracy", round(base["accuracy"], 3), 0.785)
    check("baseline val F1", base["f1"], 0.0)
    lr = res["LogisticRegression(max_iter=1000)"][1]
    for k, ref in zip(["accuracy", "precision", "recall", "f1"], [0.833, 0.646, 0.495, 0.560]):
        check(f"logreg val {k}", round(lr[k], 3), ref, 0.03)
    for name, ref_f1 in (("DecisionTreeClassifier (unrestricted)", 0.46), ("RandomForestClassifier(n_estimators=100)", 0.51)):
        train_acc, m = res[name]
        check(f"{name.split(' ')[0].split('(')[0]} train accuracy", round(train_acc, 3), 1.0)
        check(f"{name.split(' ')[0].split('(')[0]} val F1", round(m["f1"], 3), ref_f1, 0.03)

    print("\nDecision-tree max_depth sweep\n")
    sweep = []
    for depth in range(1, 11):
        pipe = make_pipe(DecisionTreeClassifier(max_depth=depth, random_state=SEED)).fit(Xtr, ytr)
        sweep.append((depth, round(accuracy_score(ytr, pipe.predict(Xtr)), 3), round(f1_score(yva, pipe.predict(Xva)), 3)))
    sw = pd.DataFrame(sweep, columns=["max_depth", "train accuracy", "val churn F1"])
    print(sw.to_string(index=False))
    best = sw.loc[sw["val churn F1"].idxmax()]
    print(f"\nbest validation F1: depth {int(best['max_depth'])} ({best['val churn F1']:.3f})")

    check("train acc depth 1", sw.loc[0, "train accuracy"], 0.815, 0.03)
    check("train acc depth 10", sw.loc[9, "train accuracy"], 0.957, 0.03)
    check("best depth in 5..7", int(best["max_depth"]) in (5, 6, 7), True)
    check("best val F1", best["val churn F1"], 0.545, 0.03)
    check("val F1 depth 10", sw.loc[9, "val churn F1"], 0.44, 0.03)
# ---------------------------------------------------------------------------------------------- task 5
def task5_tune(train: pd.DataFrame):
    """B5 -- 5-fold stratified grid searches (scoring=F1) on the training rows only. Returns the two tuned pipelines."""
    print("\n## B5. Tuning with 5-fold stratified cross-validation (training rows only)\n")
    features = NUMERIC + CATEGORICAL
    Xtr, ytr = train[features], train[TARGET]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    lr_grid = {"model__C": [0.01, 0.1, 1, 10, 100]}
    rf_grid = {"model__n_estimators": [50, 100, 150],
               "model__max_depth": [3, 4, 5, 6, 8],
               "model__max_features": [3, 4, 5]}
    gs_lr = GridSearchCV(make_pipe(LogisticRegression(max_iter=1000)), lr_grid, cv=cv, scoring="f1").fit(Xtr, ytr)
    gs_rf = GridSearchCV(make_pipe(RandomForestClassifier(random_state=SEED)), rf_grid, cv=cv, scoring="f1").fit(Xtr, ytr)

    n_comb = len(gs_rf.cv_results_["params"])
    n_fits = n_comb * cv.get_n_splits()
    print(f"random forest grid: {n_comb} combinations x {cv.get_n_splits()} folds = {n_fits} model fits "
          f"(+1 refit of the best on all training rows)")
    print(f"logistic regression grid: {len(lr_grid['model__C'])} x 5 = {len(lr_grid['model__C']) * 5} fits\n")

    lr_table = pd.DataFrame({"C": lr_grid["model__C"],
                             "mean CV F1": gs_lr.cv_results_["mean_test_score"].round(3),
                             "std": gs_lr.cv_results_["std_test_score"].round(3)})
    print("Logistic regression: CV F1 per C")
    print(lr_table.to_string(index=False))

    rf_top = (pd.DataFrame(gs_rf.cv_results_["params"]).rename(columns=lambda c: c.replace("model__", ""))
              .assign(mean_cv_f1=gs_rf.cv_results_["mean_test_score"].round(3),
                      std=gs_rf.cv_results_["std_test_score"].round(3))
              .sort_values("mean_cv_f1", ascending=False).head(5))
    print("\nRandom forest: top 5 of 45 settings")
    print(rf_top.to_string(index=False))

    best = []
    for name, gs in (("logistic regression", gs_lr), ("random forest", gs_rf)):
        i = gs.best_index_
        params = {k.replace("model__", ""): v for k, v in gs.best_params_.items()}
        best.append((name, params, round(gs.cv_results_["mean_test_score"][i], 3), round(gs.cv_results_["std_test_score"][i], 3)))
    print("\nBest settings")
    print(pd.DataFrame(best, columns=["model", "best params", "best mean CV F1", "std across folds"]).to_string(index=False))

    check("RF grid combinations", n_comb, 45)
    check("RF grid fits", n_fits, 225)
    check("logreg best CV F1", best[0][2], 0.507, 0.03)
    check("logreg CV F1 std", best[0][3], 0.035, 0.03)
    check("RF best CV F1", best[1][2], 0.434, 0.03)
    check("RF CV F1 std", best[1][3], 0.060, 0.03)
    return gs_lr.best_estimator_, gs_rf.best_estimator_

# ---------------------------------------------------------------------------------------------- task 6
THRESHOLDS = np.round(np.arange(0.10, 0.9001, 0.05), 2)     # 0.10, 0.15, ..., 0.90


def cost(y_true, y_pred) -> int:
    """Business cost: INR 1,200 per missed churner (FN) + INR 300 per needless offer (FP)."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return int(COST_FN * fn + COST_FP * fp)


def task6_threshold_and_test(val: pd.DataFrame, test: pd.DataFrame, best_lr, best_rf):
    """B6 -- choose each model's threshold by cost on VALIDATION, select a model by validation cost,
    and only then score the test set once. Returns (selected name, selected pipeline, its threshold)."""
    print("\n## B6. Cost-based threshold on the validation set\n")
    features = NUMERIC + CATEGORICAL
    Xva, yva, Xte, yte = val[features], val[TARGET], test[features], test[TARGET]
    models = {"random forest": best_rf, "logistic regression": best_lr}

    # --- 1. validation only: cost curve and cheapest threshold per model
    curves, chosen = {}, {}
    for name, model in models.items():
        p_val = model.predict_proba(Xva)[:, 1]
        curves[name] = [cost(yva, (p_val >= t).astype(int)) for t in THRESHOLDS]
        i = int(np.argmin(curves[name]))                 # cheapest on OUR curve; ties go to the lower threshold
        chosen[name] = (float(THRESHOLDS[i]), curves[name][i])
    curve = pd.DataFrame({"threshold": THRESHOLDS, **{f"{k} cost (INR)": v for k, v in curves.items()}})
    print(curve.to_string(index=False))
    print("\nCheapest threshold per model (validation)")
    for name, (t, c) in chosen.items():
        print(f"  {name}: threshold {t:.2f}, validation cost INR {c:,}")
    check("RF chosen threshold", chosen["random forest"][0], 0.30, 0.10)
    check("RF validation cost", chosen["random forest"][1], 51900, 5000)
    check("logreg chosen threshold", chosen["logistic regression"][0], 0.20, 0.10)
    check("logreg validation cost", chosen["logistic regression"][1], 56400, 5000)

    # --- 2. select the model on VALIDATION cost (before looking at the test set)
    selected = min(chosen, key=lambda k: chosen[k][1])
    print(f"\nselected by validation cost: {selected}")

    # --- 3. only now: one look at the test set
    print("\n### Test set (used once, after every choice above was fixed)\n")
    no_action = COST_FN * int(yte.sum())
    everybody = COST_FP * int((yte == 0).sum())
    rows = []
    for name, model in models.items():
        t = chosen[name][0]
        pred = (model.predict_proba(Xte)[:, 1] >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(yte, pred, labels=[0, 1]).ravel()
        rows.append({"model": name, "threshold": t, "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
                     "precision": round(precision_score(yte, pred), 3), "recall": round(recall_score(yte, pred), 3),
                     "F1": round(f1_score(yte, pred), 3), "cost (INR)": cost(yte, pred)})
    rows.append({"model": "policy: no action", "FN": int(yte.sum()), "TP": 0, "recall": 0.0, "cost (INR)": no_action})
    rows.append({"model": "policy: offer everybody", "TN": 0, "FP": int((yte == 0).sum()), "recall": 1.0, "cost (INR)": everybody})
    res = pd.DataFrame(rows)
    res[["TN", "FP", "FN", "TP"]] = res[["TN", "FP", "FN", "TP"]].astype("Int64")
    print(res.to_string(index=False))

    check("no-action cost", no_action, 123600)
    check("offer-everybody cost", everybody, 113100)
    for row, ref in zip(rows[:2], [(311, 66, 29, 74), (275, 102, 17, 86)]):
        for lab, r in zip(["TN", "FP", "FN", "TP"], ref):
            check(f"{row['model']} test {lab} (±15%)", row[lab], r, round(0.15 * r, 1))

    sel = next(r for r in rows if r["model"] == selected)
    share = sel["cost (INR)"] / no_action
    print(f"\nselected model ({selected}) on test: recall {sel['recall']:.3f}, F1 {sel['F1']:.3f}, "
          f"cost INR {sel['cost (INR)']:,} = {100 * share:.1f}% of no-action")
    check("selected: cost <= 60% of no-action (INR 74,160)", sel["cost (INR)"] <= 0.6 * no_action, True)
    check("selected: recall >= 0.55", sel["recall"] >= 0.55, True)
    check("selected: F1 >= 0.50", sel["F1"] >= 0.50, True)
    return selected, models[selected], chosen[selected][0]

# ---------------------------------------------------------------------------------------------- task 7
def task7_explain_persist_score(test: pd.DataFrame, best_lr, best_rf, selected: str, final_model, threshold: float) -> None:
    """B7 -- (a) explain both models, (b) save + reload the selected pipeline, (c) write test_scores.csv,
    (d) print the order in which the three sets were used."""
    print("\n## B7. Explain, persist and score\n")
    features = NUMERIC + CATEGORICAL
    Xte, yte = test[features], test[TARGET]

    # (a) random forest: top 5 feature importances, named by the pipeline itself
    rf_names = best_rf.named_steps["prep"].get_feature_names_out()
    imp = pd.Series(best_rf.named_steps["model"].feature_importances_, index=rf_names).sort_values(ascending=False)
    print("Random forest: top 5 feature importances")
    print(imp.head(5).round(3).rename_axis("feature").reset_index(name="importance").to_string(index=False))

    # (a) logistic regression: signed coefficients on standardised / one-hot features
    lr_names = best_lr.named_steps["prep"].get_feature_names_out()
    coefs = pd.Series(best_lr.named_steps["model"].coef_[0], index=lr_names)
    shown = ["num__support_calls_90d", "num__tenure_months", "num__n_failed_6m", "num__recency_days",
             "num__hours_watched_per_week", "cat__auto_renew_Yes", "cat__auto_renew_No", "cat__payment_mode_Cash"]
    print("\nLogistic regression: selected coefficients (standardised features)")
    print(coefs[shown].round(3).rename_axis("feature").reset_index(name="coefficient")
          .assign(sign=lambda d: np.where(d["coefficient"] > 0, "+", "-")).to_string(index=False))

    check("RF most important feature", imp.index[0], "num__support_calls_90d")
    check("RF importance support_calls_90d", round(float(imp.iloc[0]), 3), 0.20, 0.05)
    check("RF importance recency_days", round(float(imp["num__recency_days"]), 3), 0.09, 0.03)
    check("RF importance tenure_months", round(float(imp["num__tenure_months"]), 3), 0.08, 0.03)
    check("logreg coef support_calls_90d (+)", round(float(coefs["num__support_calls_90d"]), 2), 1.07, 0.15)
    check("logreg coef tenure_months (-)", round(float(coefs["num__tenure_months"]), 2), -0.51, 0.15)
    check("logreg coef n_failed_6m (+)", round(float(coefs["num__n_failed_6m"]), 2), 0.21, 0.15)

    # (b) save, reload, and prove the reloaded pipeline reproduces the test predictions exactly
    OUT.mkdir(exist_ok=True)
    model_path = OUT / "churn_model.joblib"
    joblib.dump(final_model, model_path)
    reloaded = joblib.load(model_path)
    p_orig = final_model.predict_proba(Xte)[:, 1]
    p_new = reloaded.predict_proba(Xte)[:, 1]
    same = bool(np.array_equal(p_orig, p_new)) and bool(np.array_equal(p_orig >= threshold, p_new >= threshold))
    (OUT / "churn_model_meta.json").write_text(
        json.dumps({"model": selected, "threshold": threshold, "features": features}, indent=2), encoding="utf-8")
    print(f"\nsaved {model_path.relative_to(ROOT)} ({selected}, threshold {threshold:.2f}); "
          f"reloaded model reproduces all {len(Xte)} test probabilities and predictions exactly: {same}")
    check("reloaded model reproduces test predictions", same, True)

    # (c) one row per test subscriber
    scores = pd.DataFrame({"subscriber_id": test["subscriber_id"].values, "churn_probability": p_orig,
                           "churned": yte.values})
    scores.to_csv(OUT / "test_scores.csv", index=False)
    print(f"wrote outputs/test_scores.csv: {len(scores)} rows, columns {list(scores.columns)}")
    check("test_scores rows", len(scores), 480)
    check("test_scores columns", list(scores.columns), ["subscriber_id", "churn_probability", "churned"])

    # (d) the order in which the sets were used
    print("\nOrder in which the sets were used (no imputer, scaler, encoder or threshold search saw a test row):")
    print("  1. train      -> fit preprocessing and every model; 5-fold CV grid searches (B3-B5)")
    print("  2. validation -> leakage experiment, model comparison, depth sweep, cost curve, threshold, model choice (B2, B4, B6)")
    print("  3. test       -> scored once with the two tuned models at their validation thresholds; test_scores.csv (B6, B7)")


def main() -> None:
    df = load_model_table(CLEAN)
    task1_frame(df)
    task2a_table(df)
    train, val, test = task2b_split(df)
    task2c_leakage(train, val)
    task3_preprocess(train, val, test, df)
    task4_baselines(train, val)
    best_lr, best_rf = task5_tune(train)
    selected, final_model, threshold = task6_threshold_and_test(val, test, best_lr, best_rf)
    task7_explain_persist_score(test, best_lr, best_rf, selected, final_model, threshold)

if __name__ == "__main__":
    main()