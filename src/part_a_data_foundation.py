"""Part A -- Data Foundation: audit, clean, store, query.

Run from the repository root (after `python generate_data.py`):
    python src/part_a_data_foundation.py

Reads   data/raw/{subscribers,recharges,plans}.csv
Writes  data/clean/{subscribers,recharges,plans}.csv
        data/tataplay.db                 (tables subscribers, recharges, plans)
        outputs/part_a_report.md         (every audit / cleaning / query figure, as Markdown tables for the README)

No missing value is filled here: imputation belongs inside the Part B pipeline, after the train/test split.
"""
from __future__ import annotations

import re
import shutil
import sqlite3
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CLEAN = ROOT / "data" / "clean"
DB_PATH = ROOT / "data" / "tataplay.db"
SQL_PATH = ROOT / "sql" / "queries.sql"
REPORT_PATH = ROOT / "outputs" / "part_a_report.md"

CITIES = ["Chennai", "Mumbai", "Bengaluru", "Delhi", "Hyderabad", "Pune", "Kolkata"]
CITY_ALIASES = {"bangalore": "Bengaluru", "bombay": "Mumbai", "madras": "Chennai",
                "calcutta": "Kolkata", "new delhi": "Delhi", "hyd": "Hyderabad"}
CITY_MAP = {c.lower(): c for c in CITIES} | CITY_ALIASES          # keys are trimmed, lower-cased spellings
AUTO_RENEW_MAP = {"yes": "Yes", "y": "Yes", "no": "No", "n": "No"}
AGE_MIN, AGE_MAX = 10, 100
PLAIN_NUMBER = re.compile(r"^\d+(\.\d+)?$")

report: list[str] = []          # Markdown lines collected for outputs/part_a_report.md
checks: list[tuple[str, object, object]] = []   # (checkpoint, ours, reference)


def say(text: str = "") -> None:
    print(text)
    report.append(text)


def table(df: pd.DataFrame, title: str | None = None) -> None:
    if title:
        say(f"**{title}**\n")
    say(_md_table(df))
    say()


def _md_table(df: pd.DataFrame) -> str:
    def fmt(v):
        if pd.isna(v):
            return ""
        if isinstance(v, float):
            return f"{v:,.2f}"
        if isinstance(v, int) and not isinstance(v, bool):
            return f"{v:,}"
        return str(v)
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(fmt(v.item() if hasattr(v, "item") else v) for v in row) + " |")
    return "\n".join(lines)


def check(name: str, ours, reference) -> None:
    checks.append((name, ours, reference))


# --------------------------------------------------------------------------------------------- load
def load_raw() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # Read every column as text first (only "" counts as missing) so the audit sees exactly what is in the file.
    opts = dict(dtype=str, keep_default_na=False, na_values=[""])
    subs = pd.read_csv(RAW / "subscribers.csv", **opts)
    rech = pd.read_csv(RAW / "recharges.csv", **opts)
    plans = pd.read_csv(RAW / "plans.csv")
    return subs, rech, plans


# --------------------------------------------------------------------------------------------- audit
def profile(df: pd.DataFrame, default_dtypes: pd.Series) -> pd.DataFrame:
    """Per-column dtype, missing count / % and whether every non-blank value parses as a number."""
    inferred = df.apply(lambda s: pd.to_numeric(s, errors="coerce").notna().sum() == s.notna().sum() and s.notna().any())
    return pd.DataFrame({
        "column": df.columns,
        "dtype (raw text read)": [str(df[c].dtype) for c in df.columns],
        "dtype (pandas default read)": [str(default_dtypes[c]) for c in df.columns],
        "missing": [int(df[c].isna().sum()) for c in df.columns],
        "missing %": [round(100 * df[c].isna().mean(), 2) for c in df.columns],
        "all values numeric": ["yes" if inferred[c] else "no" for c in df.columns],
    })


def audit(subs: pd.DataFrame, rech: pd.DataFrame) -> None:
    say("## A2. Audit of the raw tables\n")
    for name, df in (("subscribers.csv", subs), ("recharges.csv", rech)):
        default_dtypes = pd.read_csv(RAW / name).dtypes          # what a plain pd.read_csv infers
        say(f"**{name}** -- shape {df.shape[0]:,} rows x {df.shape[1]} columns\n")
        table(profile(df, default_dtypes))

    age = pd.to_numeric(subs["age"], errors="coerce")
    s_fig = {
        "rows": len(subs),
        "exact duplicate rows": int(subs.duplicated().sum()),
        "distinct subscriber_id": subs["subscriber_id"].nunique(),
        "blank age": int(subs["age"].isna().sum()),
        f"age values outside {AGE_MIN}-{AGE_MAX}": int(((age < AGE_MIN) | (age > AGE_MAX)).sum()),
        "blank payment_mode": int(subs["payment_mode"].isna().sum()),
        "distinct raw city spellings": subs["city"].nunique(),
        "distinct raw auto_renew spellings": subs["auto_renew"].nunique(),
        "blank next_cycle_recharge_inr": int(subs["next_cycle_recharge_inr"].isna().sum()),
    }
    sub_ids = set(subs["subscriber_id"])
    r_fig = {
        "rows": len(rech),
        "exact duplicate rows": int(rech.duplicated().sum()),
        "distinct recharge_id": rech["recharge_id"].nunique(),
        "amount_inr values that are not plain numbers": int((~rech["amount_inr"].str.match(PLAIN_NUMBER)).sum()),
        "distinct raw status spellings": rech["status"].nunique(),
        "rows whose subscriber_id is not in subscribers.csv": int((~rech["subscriber_id"].isin(sub_ids)).sum()),
    }
    ref_s = [2415, 15, 2400, 99, 6, 116, 22, 6, 516]
    ref_r = [13055, 60, 12995, 366, 6, 10]
    rows = [("subscribers", k, v, r) for (k, v), r in zip(s_fig.items(), ref_s)] + \
           [("recharges", k, v, r) for (k, v), r in zip(r_fig.items(), ref_r)]
    for t, k, v, r in rows:
        check(f"audit {t}: {k}", v, r)
    table(pd.DataFrame(rows, columns=["table", "figure", "value", "reference"]), "Audit figures")

    table(subs["city"].value_counts().rename_axis("raw city").reset_index(name="rows"), "Raw city spellings (22)")
    table(subs["auto_renew"].value_counts().rename_axis("raw auto_renew").reset_index(name="rows"), "Raw auto_renew spellings (6)")
    table(rech["status"].value_counts().rename_axis("raw status").reset_index(name="rows"), "Raw status spellings (6)")
    bad_amounts = rech.loc[~rech["amount_inr"].str.match(PLAIN_NUMBER), "amount_inr"]
    say(f"Examples of non-numeric amount_inr: {', '.join(repr(x) for x in bad_amounts.head(3))}\n")


# --------------------------------------------------------------------------------------------- clean subscribers
def clean_subscribers(raw: pd.DataFrame) -> tuple[pd.DataFrame, list[tuple[str, int]]]:
    rules: list[tuple[str, int]] = []
    df = raw.drop_duplicates().reset_index(drop=True)
    rules.append(("Drop exact duplicate rows", len(raw) - len(df)))
    assert df["subscriber_id"].is_unique, "subscriber_id still duplicated after removing exact duplicates"

    key = df["city"].str.strip().str.lower()
    unmapped = sorted(set(key) - set(CITY_MAP))
    assert not unmapped, f"unmapped city spellings: {unmapped}"
    city = key.map(CITY_MAP)
    rules.append(("city: trim, ignore case, map aliases to 7 canonical names (values changed)", int((city != df["city"]).sum())))
    df["city"] = city

    ar = df["auto_renew"].str.strip().str.lower().map(AUTO_RENEW_MAP)
    assert ar.notna().all(), "unmapped auto_renew spelling"
    rules.append(("auto_renew: map Y / yes / N / no to Yes / No (values changed)", int((ar != df["auto_renew"]).sum())))
    df["auto_renew"] = ar

    # Numeric types. Age uses the nullable Int64 dtype so that missing stays missing (no fill) and the CSV keeps whole numbers.
    int_cols = ["tenure_months", "add_on_count", "monthly_recharge_inr", "channels_watched", "support_calls_90d", "churned"]
    float_cols = ["hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week", "next_cycle_recharge_inr"]
    for c in int_cols:
        df[c] = pd.to_numeric(df[c], errors="raise").astype("int64")
    for c in float_cols:
        df[c] = pd.to_numeric(df[c], errors="raise").astype("float64")
    age = pd.to_numeric(df["age"], errors="raise")
    bad_age = age.notna() & ((age < AGE_MIN) | (age > AGE_MAX))
    rules.append((f"age outside {AGE_MIN}-{AGE_MAX} set to missing (not filled)", int(bad_age.sum())))
    df["age"] = age.mask(bad_age).astype("Int64")
    return df, rules


# --------------------------------------------------------------------------------------------- clean recharges
def clean_recharges(raw: pd.DataFrame, subs: pd.DataFrame) -> tuple[pd.DataFrame, list[tuple[str, int]], dict]:
    rules: list[tuple[str, int]] = []
    df = raw.drop_duplicates()
    rules.append(("Drop exact duplicate rows", len(raw) - len(df)))
    n = len(df)
    df = df[df["subscriber_id"].isin(subs["subscriber_id"])].reset_index(drop=True)
    rules.append(("Drop rows whose subscriber_id is not in subscribers", n - len(df)))
    assert df["recharge_id"].is_unique, "recharge_id still duplicated after cleaning"

    status = df["status"].str.strip().str.lower()
    rules.append(("status: lower-case (values changed)", int((status != df["status"]).sum())))
    df["status"] = status

    amount = pd.to_numeric(df["amount_inr"], errors="coerce")
    bad = amount.isna()
    monthly = df["subscriber_id"].map(subs.set_index("subscriber_id")["monthly_recharge_inr"])
    # Cross-check (not used for the value): the digits inside the text, e.g. "INR 498" -> 498, agree with the rebuilt value.
    digits = pd.to_numeric(df.loc[bad, "amount_inr"].str.extract(r"(\d+(?:\.\d+)?)")[0], errors="coerce")
    extra = {"rebuilt amounts whose text digits equal monthly_recharge_inr": int((digits == monthly[bad]).sum()),
             "rebuilt amounts": int(bad.sum())}
    df["amount_inr"] = amount.where(~bad, monthly)
    assert df["amount_inr"].notna().all()
    if (df["amount_inr"] % 1 == 0).all():
        df["amount_inr"] = df["amount_inr"].astype("int64")
    rules.append(("amount_inr: text that is not a number rebuilt as the subscriber's monthly_recharge_inr", int(bad.sum())))

    dates = pd.to_datetime(df["recharge_date"], format="%Y-%m-%d", errors="coerce")
    assert dates.notna().all(), "unparseable recharge_date"
    df["recharge_date"] = dates
    rules.append(("recharge_date parsed as a date (rows that failed to parse)", int(dates.isna().sum())))
    return df, rules, extra


# --------------------------------------------------------------------------------------------- store
def store(subs: pd.DataFrame, rech: pd.DataFrame, plans: pd.DataFrame) -> None:
    CLEAN.mkdir(parents=True, exist_ok=True)
    subs.to_csv(CLEAN / "subscribers.csv", index=False)
    rech.to_csv(CLEAN / "recharges.csv", index=False, date_format="%Y-%m-%d")
    shutil.copyfile(RAW / "plans.csv", CLEAN / "plans.csv")             # plans is copied unchanged

    if DB_PATH.exists():
        DB_PATH.unlink()                                                 # rebuild from scratch on every run
    rech_db = rech.assign(recharge_date=rech["recharge_date"].dt.strftime("%Y-%m-%d"))   # ISO text sorts correctly in SQLite
    with sqlite3.connect(DB_PATH) as con:
        subs.to_sql("subscribers", con, index=False)
        rech_db.to_sql("recharges", con, index=False)
        plans.to_sql("plans", con, index=False)
        con.execute("CREATE UNIQUE INDEX ix_subscribers_id ON subscribers(subscriber_id)")
        con.execute("CREATE UNIQUE INDEX ix_recharges_id ON recharges(recharge_id)")
        con.execute("CREATE INDEX ix_recharges_sub ON recharges(subscriber_id, status)")
        con.execute("CREATE UNIQUE INDEX ix_plans_id ON plans(plan_id)")
    con.close()


# --------------------------------------------------------------------------------------------- query
def load_queries() -> dict[str, str]:
    text = SQL_PATH.read_text(encoding="utf-8")
    parts = re.split(r"^--\s*name:\s*(\S+)\s*$", text, flags=re.M)
    return {parts[i]: parts[i + 1].strip() for i in range(1, len(parts), 2)}


def run_queries(subs: pd.DataFrame, rech: pd.DataFrame, plans: pd.DataFrame) -> None:
    q = load_queries()
    with sqlite3.connect(DB_PATH) as con:
        res = {name: pd.read_sql_query(sql, con) for name, sql in q.items()}
    con.close()

    say("## A5. Queries (sql/queries.sql, run against data/tataplay.db)\n")

    # Q1
    q1 = res["Q1_revenue_by_plan"]
    table(q1, "Q1 -- revenue by plan (successful recharges)")
    ref_q1 = {"Premium": (1471199, 860.35, 339), "Standard": (1323622, 492.60, 559), "Standard HD": (1283471, 645.61, 407),
              "Premium Plus": (1262398, 1075.30, 228), "Basic": (782554, 326.61, 493), "Basic Lite": (334329, 224.83, 298)}
    for row in q1.itertuples(index=False):
        check(f"Q1 {row.plan_name}", (int(row.total_revenue_inr), round(row.avg_recharge_inr, 2), int(row.distinct_subscribers)),
              ref_q1[row.plan_name])
    check("Q1 order (by revenue desc)", list(q1["plan_name"]), list(ref_q1))
    ok = rech[rech["status"] == "success"].merge(subs[["subscriber_id", "plan_id"]], on="subscriber_id").merge(plans, on="plan_id")
    g = ok.groupby("plan_name").agg(total_revenue_inr=("amount_inr", "sum"), avg_recharge_inr=("amount_inr", "mean"),
                                    distinct_subscribers=("subscriber_id", "nunique")).loc["Premium"]
    pandas_row = (int(g.total_revenue_inr), round(float(g.avg_recharge_inr), 2), int(g.distinct_subscribers))
    sql_row = q1.set_index("plan_name").loc["Premium"]
    sql_row = (int(sql_row.total_revenue_inr), round(float(sql_row.avg_recharge_inr), 2), int(sql_row.distinct_subscribers))
    say(f"pandas groupby confirmation for Premium: SQL {sql_row} vs pandas {pandas_row} -> "
        f"{'MATCH' if sql_row == pandas_row else 'MISMATCH'}\n")
    check("Q1 pandas groupby confirms Premium row", pandas_row, sql_row)

    # Q2
    q2 = res["Q2_never_recharged"]
    n_ten0 = int((q2["tenure_months"] == 0).sum())
    say(f"**Q2 -- subscribers who never successfully recharged:** {len(q2)} subscribers, of whom {n_ten0} have tenure_months = 0.\n")
    table(q2["tenure_months"].value_counts().sort_index().rename_axis("tenure_months").reset_index(name="subscribers"),
          "Q2 -- breakdown by tenure_months")
    inner = len(pd.merge(subs, rech[rech["status"] == "success"], on="subscriber_id")["subscriber_id"].unique())
    say(f"An INNER JOIN of subscribers to successful recharges returns {inner:,} distinct subscribers, i.e. "
        f"{len(subs) - inner} fewer than the {len(subs):,} in the table.\n")
    check("Q2 never-recharged subscribers", len(q2), 76)
    check("Q2 of which tenure_months = 0", n_ten0, 68)

    # Q3
    q3 = res["Q3_city_ranking"]
    per_city = (q3.groupby("city").agg(rank_1=("rank_", lambda s: int((s == 1).sum())),
                                       dense_rank_1=("dense_rank_", lambda s: int((s == 1).sum())),
                                       row_number_1=("row_number_", lambda s: int((s == 1).sum())))
                .reset_index())
    table(per_city, "Q3 -- subscribers holding position 1 per city")
    kol = q3[q3["city"] == "Kolkata"].head(4)
    table(kol, "Q3 -- Kolkata, first four rows")
    ref_rank1 = {"Bengaluru": 10, "Chennai": 10, "Delhi": 5, "Hyderabad": 5, "Kolkata": 2, "Mumbai": 6, "Pune": 4}
    check("Q3 RANK()=1 per city", dict(zip(per_city["city"], per_city["rank_1"])), ref_rank1)
    check("Q3 ROW_NUMBER()=1 per city always 1", set(per_city["row_number_1"]), {1})
    check("Q3 Kolkata first four",
          [(r.subscriber_id, int(r.total_inr), int(r.rank_), int(r.dense_rank_), int(r.row_number_)) for r in kol.itertuples()],
          [("TP00074", 6876, 1, 1, 1), ("TP00917", 6876, 1, 1, 2), ("TP00143", 6582, 3, 2, 3), ("TP01355", 6582, 3, 2, 4)])

    # Q4
    q4 = res["Q4_running_total_TP00010"]
    table(q4, "Q4 -- running total for TP00010")
    check("Q4 rows", len(q4), 5)
    check("Q4 final running total", int(q4["running_total_inr"].iloc[-1]), 2490)


# --------------------------------------------------------------------------------------------- main
def main() -> None:
    subs_raw, rech_raw, plans = load_raw()
    say("# Part A report (generated by src/part_a_data_foundation.py)\n")
    audit(subs_raw, rech_raw)

    say("## A3. Clean subscribers\n")
    subs, s_rules = clean_subscribers(subs_raw)
    table(pd.DataFrame(s_rules, columns=["rule", "rows / values changed"]), "Cleaning rules applied to subscribers")
    city_counts = subs["city"].value_counts()
    table(city_counts.rename_axis("city").reset_index(name="subscribers"), "City after cleaning")
    ar_counts = subs["auto_renew"].value_counts()
    churn_n, churn_pct = int(subs["churned"].sum()), round(float(100 * subs["churned"].mean()), 2)
    say(f"- rows after cleaning: {len(subs):,}\n- auto_renew: No {ar_counts['No']:,} / Yes {ar_counts['Yes']:,}\n"
        f"- missing age: {int(subs['age'].isna().sum())}\n- missing payment_mode: {int(subs['payment_mode'].isna().sum())}\n"
        f"- missing next_cycle_recharge_inr: {int(subs['next_cycle_recharge_inr'].isna().sum())} (left blank; it is a future value)\n"
        f"- churned: {churn_n} ({churn_pct}%)\n")
    check("clean subscribers rows", len(subs), 2400)
    check("clean city counts", city_counts.to_dict(),
          {"Mumbai": 524, "Delhi": 436, "Chennai": 391, "Bengaluru": 386, "Hyderabad": 262, "Pune": 245, "Kolkata": 156})
    check("clean auto_renew No / Yes", (int(ar_counts["No"]), int(ar_counts["Yes"])), (1355, 1045))
    check("clean missing age", int(subs["age"].isna().sum()), 104)
    check("clean missing payment_mode", int(subs["payment_mode"].isna().sum()), 114)
    check("churned subscribers (count, %)", (churn_n, churn_pct), (514, 21.42))

    say("## A4. Clean recharges\n")
    rech, r_rules, extra = clean_recharges(rech_raw, subs)
    table(pd.DataFrame(r_rules, columns=["rule", "rows / values changed"]), "Cleaning rules applied to recharges")
    st = rech["status"].value_counts()
    total_success = int(rech.loc[rech["status"] == "success", "amount_inr"].sum())
    say(f"- rows after cleaning: {len(rech):,}\n- status: success {st['success']:,}, failed {st['failed']:,}, pending {st['pending']:,}\n"
        f"- total successful recharge amount: INR {total_success:,}\n"
        f"- cross-check: {extra['rebuilt amounts whose text digits equal monthly_recharge_inr']} of the {extra['rebuilt amounts']} "
        f"rebuilt amounts carry digits in the text that equal the subscriber's monthly_recharge_inr\n")
    check("clean recharges rows", len(rech), 12985)
    check("amounts rebuilt", extra["rebuilt amounts"], 364)
    check("status counts", (int(st["success"]), int(st["failed"]), int(st["pending"])), (11442, 1422, 121))
    check("total successful amount INR", total_success, 6457573)

    store(subs, rech, plans)
    with sqlite3.connect(DB_PATH) as con:
        counts = {t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("subscribers", "recharges", "plans")}
    con.close()
    say(f"Stored data/clean/*.csv and data/tataplay.db -- table rows: {counts}\n")

    run_queries(subs, rech, plans)

    say("## Checkpoints\n")
    rows = [(n, str(o), str(r), "PASS" if o == r else "FAIL") for n, o, r in checks]
    table(pd.DataFrame(rows, columns=["checkpoint", "ours", "reference", "result"]))
    n_fail = sum(r[3] == "FAIL" for r in rows)
    say(f"**{len(rows) - n_fail} / {len(rows)} checkpoints pass.**")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"\nreport written to {REPORT_PATH.relative_to(ROOT)}")
    if n_fail:
        raise SystemExit(f"{n_fail} checkpoint(s) failed")


if __name__ == "__main__":
    main()
