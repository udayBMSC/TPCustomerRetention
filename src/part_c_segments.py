"""Part C -- Segments, spend model and revenue at risk.

Run from the repository root (after Parts A and B):
    python src/part_c_segments.py

Reads  data/clean/subscribers.csv (Part A) and, from task 4, outputs/test_scores.csv (Part B).
Writes outputs/segments.csv (task 2) and outputs/retention_priority.csv (task 4).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean"
OUT = ROOT / "outputs"
SEED = 42
CLUSTER_COLS = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
FINAL_K = 4          # chosen in task 1 (elbow + silhouette + business interpretability)


def check(name, ours, ref, tol=None):
    """Print PASS/FAIL for a reference checkpoint (exact, or within tol)."""
    ok = ours == ref if tol is None else abs(ours - ref) <= tol
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: ours {ours} | reference {ref}{'' if tol is None else f' ± {tol}'}")
    return ok


# ---------------------------------------------------------------------------------------------- task 1
def task1_kmeans(subs: pd.DataFrame):
    """C1 -- standardise the three columns of all 2,400 subscribers and fit K-means for K = 2..8."""
    print("## C1. K-means on tenure, weekly hours and monthly recharge (standardised)\n")
    print(f"rows: {len(subs):,}; columns: {CLUSTER_COLS}; missing values: {int(subs[CLUSTER_COLS].isna().sum().sum())}\n")
    scaler = StandardScaler().fit(subs[CLUSTER_COLS])
    Z = scaler.transform(subs[CLUSTER_COLS])

    reference = {2: (3728.2, 0.420), 3: (2813.0, 0.346), 4: (2193.9, 0.340), 5: (1781.1, 0.343),
                 6: (1502.5, 0.344), 7: (1292.8, 0.364), 8: (1191.4, 0.336)}
    rows, prev = [], None
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Z)
        sil = silhouette_score(Z, km.labels_)
        drop = np.nan if prev is None else round(100 * (prev - km.inertia_) / prev, 1)
        rows.append((k, round(km.inertia_, 1), drop, round(sil, 3)))
        prev = km.inertia_
    table = pd.DataFrame(rows, columns=["K", "inertia", "inertia drop vs K-1 (%)", "silhouette"])
    print(table.to_string(index=False))
    print(f"\nbest silhouette: K={int(table.loc[table['silhouette'].idxmax(), 'K'])}; chosen K = {FINAL_K}\n")

    for k, inertia, _, sil in rows:
        ref_in, ref_sil = reference[k]
        check(f"K={k} inertia (±5%)", inertia, ref_in, round(0.05 * ref_in, 1))
        check(f"K={k} silhouette", sil, ref_sil, 0.03)
    return scaler, Z


# ---------------------------------------------------------------------------------------------- task 2
NEW_SUBSCRIBER = {"tenure_months": 4, "hours_watched_per_week": 15, "monthly_recharge_inr": 520}
ACTIONS = {
    "Premium Bingers": "Protect the relationship: priority technician slots, early access to new sports and HD content.",
    "Loyal Mainstream": "Grow value: suggest an HD upgrade or one add-on pack that matches their viewing.",
    "Budget Light Viewers": "Keep it cheap and simple: push auto-renew on UPI and a lower-priced pack instead of cancellation.",
    "At-Risk Newcomers": "Onboard actively: welcome call in the first 3 months, auto-renew setup, fix failed recharges fast.",
}


def name_segments(profile: pd.DataFrame) -> dict:
    """Name clusters from their profile (cluster numbers carry no meaning):
    highest churn rate -> At-Risk, highest mean monthly recharge -> Premium,
    of the other two the one with fewer weekly hours -> Budget Light Viewers, the other -> Loyal Mainstream."""
    names = {int(profile["churn_rate"].idxmax()): "At-Risk Newcomers",
             int(profile["mean_monthly_recharge_inr"].idxmax()): "Premium Bingers"}
    rest = profile.drop(index=list(names)).sort_values("mean_hours_per_week")
    names[int(rest.index[0])] = "Budget Light Viewers"
    for i in rest.index[1:]:
        names[int(i)] = "Loyal Mainstream"
    return names


def task2_profile_assign(subs: pd.DataFrame, scaler: StandardScaler, Z: np.ndarray) -> pd.DataFrame:
    """C2 -- fit the chosen K, profile and name the segments, assign a new subscriber by hand, write segments.csv."""
    print(f"\n## C2. Profile, name and assign (K = {FINAL_K})\n")
    km = KMeans(n_clusters=FINAL_K, n_init=10, random_state=SEED).fit(Z)
    subs = subs.assign(segment_id=km.labels_)

    # profile -- the churn label only DESCRIBES the segments; it was not used to build them
    prof = subs.groupby("segment_id").agg(size=("subscriber_id", "size"),
                                          mean_tenure_months=("tenure_months", "mean"),
                                          mean_hours_per_week=("hours_watched_per_week", "mean"),
                                          mean_monthly_recharge_inr=("monthly_recharge_inr", "mean"),
                                          churn_rate=("churned", "mean"))
    names = name_segments(prof)
    prof.insert(0, "segment_name", prof.index.map(names))
    print(prof.round(3).to_string())
    print("\nrecommended action per segment:")
    for sid, row in prof.iterrows():
        print(f"  {sid} {row['segment_name']}: {ACTIONS[row['segment_name']]}")
    print("(cluster numbers are only labels with no order)")

    at_risk = prof.loc[prof["churn_rate"].idxmax()]
    premium = prof.loc[prof["mean_monthly_recharge_inr"].idxmax()]
    check("K=4 sizes", sorted(prof["size"].tolist()), sorted([593, 543, 480, 784]))
    check("At-Risk size", int(at_risk["size"]), 784)
    check("At-Risk mean tenure", round(at_risk["mean_tenure_months"], 2), 6.3, 0.2)
    check("At-Risk churn rate", round(at_risk["churn_rate"], 3), 0.33, 0.01)
    check("Premium size", int(premium["size"]), 480)
    check("Premium mean monthly recharge", round(premium["mean_monthly_recharge_inr"], 1), 942, 2)
    check("Premium churn rate", round(premium["churn_rate"], 3), 0.11, 0.01)

    # assign a new subscriber BY HAND: scale with the fitted scaler, Euclidean distance to every centroid
    print("\nAssigning a new subscriber by hand")
    x = np.array([NEW_SUBSCRIBER[c] for c in CLUSTER_COLS], dtype=float)
    z = (x - scaler.mean_) / scaler.scale_                          # same as scaler.transform, written out
    dists = np.sqrt(((km.cluster_centers_ - z) ** 2).sum(axis=1))
    order = np.argsort(dists)
    print(f"  raw:    {NEW_SUBSCRIBER}")
    print(f"  scaled: {np.round(z, 3).tolist()}  (scaler mean {np.round(scaler.mean_, 2).tolist()}, "
          f"scale {np.round(scaler.scale_, 2).tolist()})")
    for i in order:
        print(f"  distance to segment {i} ({names[int(i)]}): {dists[i]:.3f}")
    pred = int(km.predict(scaler.transform(pd.DataFrame([NEW_SUBSCRIBER])[CLUSTER_COLS]))[0])
    print(f"  nearest by hand: segment {order[0]} ({names[int(order[0])]}); kmeans.predict: segment {pred} "
          f"-> {'agrees' if pred == order[0] else 'DISAGREES'}")
    check("hand assignment == kmeans.predict", int(order[0]) == pred, True)
    check("nearest segment is At-Risk", names[int(order[0])], "At-Risk Newcomers")
    check("distance to nearest", round(float(dists[order[0]]), 3), 0.15, 0.05)
    check("distance to next nearest", round(float(dists[order[1]]), 3), 1.7, 0.1)

    subs["segment_name"] = subs["segment_id"].map(names)
    out = subs[["subscriber_id", "segment_id", "segment_name"]]
    out.to_csv(OUT / "segments.csv", index=False)
    print(f"\nwrote outputs/segments.csv: {len(out):,} rows, columns {list(out.columns)}")
    check("segments.csv rows", len(out), 2400)
    return subs


# ---------------------------------------------------------------------------------------------- task 3
VIEWING = ["hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week", "channels_watched"]
SPEND_FEATURES = ["monthly_recharge_inr", "tenure_months", "hours_watched_per_week", "hd_hours_per_week",
                  "sports_hours_per_week", "channels_watched", "support_calls_90d"]
ALPHAS = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]


def scaled(model) -> Pipeline:
    """StandardScaler followed by `model`."""
    return Pipeline([("scale", StandardScaler()), ("model", model)])


def task3_spend_model(subs: pd.DataFrame) -> Pipeline:
    """C3 -- (a) collinearity, (b) Linear / Ridge / Lasso spend models, (c) Lasso zeros, (d) coefficient stability.
    Returns the best Ridge pipeline (used for revenue at risk in task 4)."""
    print("\n## C3. Collinearity and the next-cycle spend model\n")

    # (a) correlation of the four viewing columns (all 2,400 subscribers)
    corr = subs[VIEWING].corr()
    print(corr.round(3).to_string())
    pairs = [(a, b, round(corr.loc[a, b], 3)) for i, a in enumerate(VIEWING) for b in VIEWING[i + 1:]]
    pairs = sorted(pairs, key=lambda p: -abs(p[2]))
    print("\npairs (|r| > 0.9 marked *):")
    for a, b, r in pairs:
        print(f"  {'*' if abs(r) > 0.9 else ' '} {a} - {b}: {r}")
    reference = {("hours_watched_per_week", "hd_hours_per_week"): 0.979,
                 ("hours_watched_per_week", "sports_hours_per_week"): 0.947,
                 ("hours_watched_per_week", "channels_watched"): 0.938,
                 ("hd_hours_per_week", "sports_hours_per_week"): 0.927,
                 ("hd_hours_per_week", "channels_watched"): 0.921}
    for (a, b), r in reference.items():
        check(f"corr {a.split('_')[0]}-{b.split('_')[0]}", round(corr.loc[a, b], 3), r, 0.005)
    check("pairs above 0.9", sum(abs(r) > 0.9 for *_, r in pairs), 5)

    # (b) spend model on stayers only
    stay = subs[subs["churned"] == 0]
    X, y = stay[SPEND_FEATURES], stay["next_cycle_recharge_inr"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED)
    print(f"\nstayers: {len(stay):,} -> train {len(Xtr):,} / test {len(Xte):,}")
    check("spend split train/test", (len(Xtr), len(Xte)), (1508, 378))

    searches = {"LinearRegression": None,
                "Ridge": GridSearchCV(scaled(Ridge()), {"model__alpha": ALPHAS}, cv=5, scoring="r2"),
                "Lasso": GridSearchCV(scaled(Lasso(max_iter=10000)), {"model__alpha": ALPHAS}, cv=5, scoring="r2")}
    rows, fitted = [], {}
    for name, gs in searches.items():
        if gs is None:
            est = scaled(LinearRegression()).fit(Xtr, ytr)
            alpha, cv_r2 = np.nan, cross_val_score(scaled(LinearRegression()), Xtr, ytr, cv=5, scoring="r2").mean()
        else:
            gs.fit(Xtr, ytr)
            est, alpha, cv_r2 = gs.best_estimator_, gs.best_params_["model__alpha"], gs.best_score_
        p = est.predict(Xte)
        rows.append((name, alpha, round(cv_r2, 4), round(r2_score(yte, p), 4),
                     round(mean_absolute_error(yte, p), 2), round(float(np.sqrt(mean_squared_error(yte, p))), 2)))
        fitted[name] = est
    print(pd.DataFrame(rows, columns=["model", "best alpha", "CV R2", "test R2", "test MAE", "test RMSE"]).to_string(index=False))
    for name, _, _, r2, mae, rmse in rows:
        check(f"{name} test R2", r2, 0.993, 0.003)
        check(f"{name} test MAE", mae, 20, 3)
        check(f"{name} test RMSE", rmse, 25, 3)
    check("Ridge best alpha", rows[1][1], 0.01)
    check("Lasso best alpha", rows[2][1], 0.1)

    # (c) coefficients and Lasso zeros
    coef = pd.DataFrame({n: fitted[n].named_steps["model"].coef_ for n in fitted}, index=SPEND_FEATURES)
    print("\ncoefficients on standardised features")
    print(coef.round(3).to_string())
    zeros = [f for f, v in coef["Lasso"].items() if v == 0.0]
    print(f"\nLasso coefficients exactly zero: {zeros}")
    check("Lasso zero coefficients", sorted(zeros), sorted(["tenure_months", "hours_watched_per_week", "channels_watched"]))

    # (d) stability on five 80% subsamples of the training rows
    i_hours = SPEND_FEATURES.index("hours_watched_per_week")
    stab = []
    for k in range(5):
        Xs = Xtr.sample(frac=0.8, random_state=k)
        ys = ytr.loc[Xs.index]
        lin = scaled(LinearRegression()).fit(Xs, ys).named_steps["model"].coef_[i_hours]
        rid = scaled(Ridge(alpha=30)).fit(Xs, ys).named_steps["model"].coef_[i_hours]
        stab.append((k, round(lin, 3), round(rid, 3)))
    st = pd.DataFrame(stab, columns=["random_state", "LinearRegression coef(hours)", "Ridge(alpha=30) coef(hours)"])
    print("\ncoefficient of hours_watched_per_week on five 80% subsamples")
    print(st.to_string(index=False))
    lin_sd0, rid_sd0 = np.std(st.iloc[:, 1]), np.std(st.iloc[:, 2])
    lin_sd1, rid_sd1 = np.std(st.iloc[:, 1], ddof=1), np.std(st.iloc[:, 2], ddof=1)
    print(f"population std (ddof=0): linear {lin_sd0:.3f} vs Ridge {rid_sd0:.3f}")
    print(f"sample std (ddof=1):     linear {lin_sd1:.3f} vs Ridge {rid_sd1:.3f}")
    check("stability std linear (ddof=0)", round(lin_sd0, 2), 1.95, 0.3)
    check("stability std Ridge (ddof=0)", round(rid_sd0, 2), 0.90, 0.3)
    check("Ridge clearly more stable", rid_sd0 < 0.6 * lin_sd0, True)
    return fitted["Ridge"]


# ---------------------------------------------------------------------------------------------- task 4
def task4_revenue_at_risk(subs: pd.DataFrame, ridge: Pipeline) -> None:
    """C4 -- churn probability (Part B, test set) x predicted next recharge (best Ridge) -> top 15 by revenue at risk."""
    print("\n## C4. Revenue at risk (Part B test subscribers)\n")
    scores = pd.read_csv(OUT / "test_scores.csv")                     # 480 rows from Part B
    df = scores.merge(subs[["subscriber_id", "segment_name"] + SPEND_FEATURES], on="subscriber_id", how="left")
    assert len(df) == 480 and df[SPEND_FEATURES].notna().all().all(), "test_scores.csv does not join cleanly"

    df["predicted_next_recharge_inr"] = ridge.predict(df[SPEND_FEATURES])     # every test subscriber, leavers too
    df["revenue_at_risk_inr"] = df["churn_probability"] * df["predicted_next_recharge_inr"]
    cols = ["subscriber_id", "churn_probability", "predicted_next_recharge_inr", "revenue_at_risk_inr",
            "segment_name", "churned"]
    top = df.sort_values("revenue_at_risk_inr", ascending=False).head(15)[cols]
    top.to_csv(OUT / "retention_priority.csv", index=False)

    print(top.round(3).to_string(index=False))
    n_churned = int(top["churned"].sum())
    print(f"\nrevenue at risk, top 15: INR {top['revenue_at_risk_inr'].sum():,.2f}")
    print(f"revenue at risk, all 480 test subscribers: INR {df['revenue_at_risk_inr'].sum():,.2f}")
    print(f"actually churned among the top 15: {n_churned} (test base rate {df['churned'].mean():.1%})")
    print("segments in the top 15: " + ", ".join(f"{k} {v}" for k, v in top["segment_name"].value_counts().items()))
    print(f"wrote outputs/retention_priority.csv: {len(top)} rows, columns {cols}")
    check("retention_priority rows", len(top), 15)
    check("top 15: at least 9 churned", n_churned >= 9, True)
    check("top 15 churned (reference random forest)", n_churned, 12)


def main() -> None:
    subs = pd.read_csv(CLEAN / "subscribers.csv")
    OUT.mkdir(exist_ok=True)
    scaler, Z = task1_kmeans(subs)
    subs = task2_profile_assign(subs, scaler, Z)
    ridge = task3_spend_model(subs)
    task4_revenue_at_risk(subs, ridge)


if __name__ == "__main__":
    main()
