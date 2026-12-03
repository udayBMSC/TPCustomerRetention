# Tata Play Subscriber Retention & Support Copilot

## Overview

An internal tool for a (fictional) Tata Play retention and support team, built in four connected Parts. Each Part reads what the previous one produced:

| Part | What it does | Main outputs |
|---|---|---|
| A | Audits the raw subscriber and recharge exports, cleans them, stores them in SQLite and answers four SQL questions | `data/clean/*.csv`, `data/tataplay.db`, `sql/queries.sql` |
| B | Churn prediction for April 2026 | `outputs/churn_model.joblib`, `outputs/test_scores.csv` |
| C | Subscriber segments, next-cycle spend model, revenue at risk | `outputs/segments.csv`, `outputs/retention_priority.csv` |
| D | Ticket classifier, validated ticket extraction, policy RAG assistant, retention-brief writer | `outputs/ticket_classification.csv`, `outputs/ticket_extractions.jsonl`, `outputs/rag_eval.csv`, `outputs/retention_briefs.jsonl` |

All data is synthetic, produced by `generate_data.py`. Every language-model call goes through the offline `mock_llm.py`. Both supplied files are committed unmodified. All amounts are in INR.

**Environment used:** Python 3.13.6 on Windows 11, SQLite 3.50.4, pandas 3.1.2, numpy 2.5.5, scikit-learn 1.9.1, joblib 1.6.0, pydantic 2.14.4, langchain-core 1.8.5, chromadb 1.5.9. `requirements.txt` holds the full `pip freeze`.

## Reproduce

Run these from the repository root. On Windows, activate with `.venv\Scripts\activate`. On macOS or Linux, use `source .venv/bin/activate`.

1. `python -m venv .venv`
2. `.venv\Scripts\activate` (Windows) or `source .venv/bin/activate` (macOS / Linux)
3. `pip install -r requirements.txt`
4. `python generate_data.py`. The last line must be `generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`.
5. `python src/part_a_data_foundation.py`. This writes `data/clean/`, `data/tataplay.db` and `outputs/part_a_report.md`. It prints 40 reference checkpoints and exits with an error if any of them fails.

## Part A

Script: [src/part_a_data_foundation.py](src/part_a_data_foundation.py). Queries: [sql/queries.sql](sql/queries.sql). Each run also writes every table below to `outputs/part_a_report.md`, together with a PASS/FAIL table that compares each figure with the brief's reference. All **40 / 40** checkpoints pass.

### A1. Set up and generate

- I created a virtual environment in `.venv` and wrote `requirements.txt` with `pip freeze`.
- `.gitignore` lists `.env`, `.venv` / `venv/` and `__pycache__/`.
- `python generate_data.py` prints `generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`. Running it again reproduces the committed raw files byte for byte (`git status` stays clean).

### A2. Audit of the raw tables

To audit what the file really contains, every column is read as text and only an empty cell counts as missing (`keep_default_na=False`). The "pandas default read" column shows the type a plain `pd.read_csv` would infer.

**subscribers.csv**: 2,415 rows × 17 columns

| column | dtype (text read) | dtype (pandas default read) | missing | missing % |
|---|---|---|---|---|
| subscriber_id | str | str | 0 | 0.00 |
| city | str | str | 0 | 0.00 |
| plan_id | str | str | 0 | 0.00 |
| tenure_months | str | int64 | 0 | 0.00 |
| age | str | float64 | 99 | 4.10 |
| payment_mode | str | str | 116 | 4.80 |
| auto_renew | str | str | 0 | 0.00 |
| add_on_count | str | int64 | 0 | 0.00 |
| monthly_recharge_inr | str | int64 | 0 | 0.00 |
| hours_watched_per_week | str | float64 | 0 | 0.00 |
| hd_hours_per_week | str | float64 | 0 | 0.00 |
| sports_hours_per_week | str | float64 | 0 | 0.00 |
| channels_watched | str | int64 | 0 | 0.00 |
| support_calls_90d | str | int64 | 0 | 0.00 |
| closure_request_logged | str | str | 0 | 0.00 |
| next_cycle_recharge_inr | str | float64 | 516 | 21.37 |
| churned | str | int64 | 0 | 0.00 |

**recharges.csv**: 13,055 rows × 6 columns. No column has a missing value. Every column is read as `str` by default, including `amount_inr`, because some amounts arrive as text such as `INR 299`.

| column | dtype (text read) | dtype (pandas default read) | missing | missing % |
|---|---|---|---|---|
| recharge_id | str | str | 0 | 0.00 |
| subscriber_id | str | str | 0 | 0.00 |
| recharge_date | str | str | 0 | 0.00 |
| amount_inr | str | str | 0 | 0.00 |
| status | str | str | 0 | 0.00 |
| channel | str | str | 0 | 0.00 |

**Audit figures** (all match the reference exactly)

| table | figure | value |
|---|---|---|
| subscribers | rows | 2,415 |
| subscribers | exact duplicate rows | 15 |
| subscribers | distinct subscriber_id | 2,400 |
| subscribers | blank age | 99 |
| subscribers | age values outside 10–100 | 6 |
| subscribers | blank payment_mode | 116 |
| subscribers | distinct raw city spellings | 22 |
| subscribers | distinct raw auto_renew spellings | 6 (`No`, `Yes`, `N`, `no`, `Y`, `yes`) |
| subscribers | blank next_cycle_recharge_inr | 516 |
| recharges | rows | 13,055 |
| recharges | exact duplicate rows | 60 |
| recharges | distinct recharge_id | 12,995 |
| recharges | amount_inr values that are not plain numbers | 366 (e.g. `INR 299`) |
| recharges | distinct raw status spellings | 6 (`success`, `Success`, `SUCCESS`, `failed`, `FAILED`, `pending`) |
| recharges | rows whose subscriber_id is not in subscribers.csv | 10 (`TP09000`–`TP09009`) |

### A3. Clean subscribers

| # | rule | rows / values changed |
|---|---|---|python src/part_a_data_foundation.py
| 1 | Drop exact duplicate rows. Afterwards `subscriber_id` is unique, which the script asserts. | 15 rows removed (2,415 → 2,400) |
| 2 | `city`: trim spaces and ignore case, then map Bangalore → Bengaluru, Bombay → Mumbai, Madras → Chennai, Calcutta → Kolkata, New Delhi → Delhi, Hyd → Hyderabad. The script fails if any spelling is left unmapped. | 892 values changed (22 spellings → 7 cities) |
| 3 | `auto_renew`: `Y` / `yes` → `Yes`, `N` / `no` → `No` | 695 values changed |
| 4 | `age` outside 10–100 (0, −1, 150, 999) set to missing, not filled. Stored as nullable integer. | 6 values |
| 5 | Numeric columns cast to int / float. `next_cycle_recharge_inr` is left blank for leavers. | 0 values changed |

| city | subscribers |
|---|---|
| Mumbai | 524 |
| Delhi | 436 |
| Chennai | 391 |
| Bengaluru | 386 |
| Hyderabad | 262 |
| Pune | 245 |
| Kolkata | 156 |

- auto_renew: **No 1,355 / Yes 1,045**
- missing values left in place: **age 104** (99 blank + 6 impossible − 1 in a removed duplicate), **payment_mode 114**, next_cycle_recharge_inr 514 (exactly the churners)
- churned: **514 subscribers (21.42%)**

### A4. Clean recharges

| # | rule | rows / values changed |
|---|---|---|
| 1 | Drop exact duplicate rows | 60 rows removed (13,055 → 12,995) |
| 2 | Drop rows whose `subscriber_id` is not in the clean subscribers table | 10 rows removed (12,995 → **12,985**) |
| 3 | `status`: trim and lower-case | 5,099 values changed (6 spellings → 3) |
| 4 | `amount_inr`: convert to a number. Text that cannot be converted (e.g. `INR 498`) is rebuilt as that subscriber's `monthly_recharge_inr`. As a cross-check, the digits inside all 364 texts equal the rebuilt value. | **364** values rebuilt |
| 5 | `recharge_date` parsed as a date (`%Y-%m-%d`) | 0 failures |

- status: **success 11,442, failed 1,422, pending 121**
- total successful recharge amount: **INR 6,457,573**
- The audit counted 366 non-numeric amounts. Only 364 are rebuilt because 2 of them were in rows removed as duplicates.
- `data/clean/plans.csv` is a byte-for-byte copy of the raw file.

**No missing value is filled in Part A.** Age (104) and payment_mode (114) stay missing. Filling them here would use statistics from every subscriber, including the ones that end up in the Part B test set, and so leak test information into training. Imputation is therefore done inside the Part B pipeline after the split, fitted on training rows only. `next_cycle_recharge_inr` is blank because the subscriber left. That is a real outcome, not a gap, so it must never be filled.

### A5. Store and query

`data/tataplay.db` is rebuilt from scratch on every run with `DataFrame.to_sql`. It has 3 tables: subscribers 2,400 rows, recharges 12,985 rows, plans 6 rows. `recharge_date` is stored as ISO `YYYY-MM-DD` text, so it sorts correctly. The script adds unique indexes on the ID columns and an index on `recharges(subscriber_id, status)`. The four queries live in `sql/queries.sql`, each headed by a `-- name:` line, and Python runs them with `pd.read_sql_query`. Only `status = 'success'` recharges are used.

**Q1: Revenue by plan** (INNER JOIN recharges → subscribers → plans, ordered by revenue)

| plan_name | total revenue (INR) | avg recharge (INR) | distinct subscribers |
|---|---|---|---|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

A pandas `merge` + `groupby("plan_name")` confirms the Premium row: (1,471,199, 860.35, 339). It is identical to the SQL result.

**Q2: Subscribers who never successfully recharged** (LEFT JOIN, `WHERE r.recharge_id IS NULL`): **76 subscribers, of whom 68 have tenure_months = 0.** The other 8 have tenure 1 (7) or 2 (1). The `status = 'success'` filter sits in the `ON` clause, not in `WHERE`. Otherwise a subscriber whose only attempts failed would be dropped too.

Why an INNER JOIN hides them: an INNER JOIN keeps only subscribers that have at least one matching successful recharge, so these 76 have nothing to join to and drop out of the result without any error or warning. Every count or average built on that join then covers 2,324 subscribers instead of 2,400 and looks complete when it is not.

**Q3: Ranking within a city.** The query totals successful amounts per subscriber, then shows `RANK()`, `DENSE_RANK()` and `ROW_NUMBER()`, each `OVER (PARTITION BY city ORDER BY total DESC)`. `ROW_NUMBER` breaks ties by `subscriber_id`.

| city | subscribers with RANK() = 1 | DENSE_RANK() = 1 | ROW_NUMBER() = 1 |
|---|---|---|---|
| Bengaluru | 10 | 10 | 1 |
| Chennai | 10 | 10 | 1 |
| Delhi | 5 | 5 | 1 |
| Hyderabad | 5 | 5 | 1 |
| Kolkata | 2 | 2 | 1 |
| Mumbai | 6 | 6 | 1 |
| Pune | 4 | 4 | 1 |

Kolkata, first four rows:

| subscriber_id | total (INR) | RANK | DENSE_RANK | ROW_NUMBER |
|---|---|---|---|---|
| TP00074 | 6,876 | 1 | 1 | 1 |
| TP00917 | 6,876 | 1 | 1 | 2 |
| TP00143 | 6,582 | 3 | 2 | 3 |
| TP01355 | 6,582 | 3 | 2 | 4 |

For "the top spender per city" I would use **`RANK()` and keep `RANK() = 1`**. It returns every subscriber tied for the highest total (both TP00074 and TP00917 in Kolkata), and its positions still count people. `ROW_NUMBER()` would silently keep just one of the tied leaders, chosen only by the `subscriber_id` tie-break. `DENSE_RANK()` finds the same leaders at position 1, but it does not skip numbers after a tie. So a "top N" filter on it returns too many people: `DENSE_RANK() <= 2` gives 4 Kolkata subscribers.

**Q4: Running total for TP00010** (`SUM(amount_inr) OVER (ORDER BY recharge_date, recharge_id)`)

| recharge_id | recharge_date | amount_inr | running total |
|---|---|---|---|
| R000053 | 2025-10-15 | 498 | 498 |
| R000055 | 2025-12-15 | 498 | 996 |
| R000056 | 2026-01-15 | 498 | 1,494 |
| R000057 | 2026-02-15 | 498 | 1,992 |
| R000058 | 2026-03-13 | 498 | **2,490** |

5 rows. The November 2025 attempt (R000054) is missing because it was not successful.

## Part B

1. Frame the problem

| question | answer |
|---|---|
| What decision does the prediction drive? | Whether to make a retention offer to a subscriber before the April 2026 cycle. |
| Who acts, and what do they do differently? | The retention desk. It contacts flagged subscribers with the offer that the Retention Offers Policy allows, and leaves the others alone instead of discounting everyone. |
| Exact target column | `churned` (1 = cancelled in April 2026, 0 = stayed). |
| Number, category or absent? | A category: binary classification (0 / 1). |
| What does a wrong prediction cost? | Missing a subscriber who then leaves (false negative) costs **INR 1,200** in lost revenue. Offering a retention deal to a subscriber who would have stayed (false positive) costs **INR 300**. A miss is 4 times as expensive, so the alert threshold should later be chosen by cost, not left at 0.5. |

**Class balance:** 514 of 2,400 subscribers churned (**21.42%**); 1,886 stayed (78.58%). The classes are imbalanced, so accuracy alone is misleading: a model that always predicts "stays" is 78.6% accurate and catches no churners. Later tasks therefore report precision, recall, F1 and cost for the churn class.

## Part C

_To be completed._

## Part D

_To be completed._

## Limitations and Next Steps

- Part A: amounts that arrive as text are rebuilt from the subscriber's current `monthly_recharge_inr`. If a plan changed in the middle of the window, this would mis-state the older amounts. Here the digits in the text match in all 364 cases.
- Part A: impossible ages become missing rather than being corrected. The true age is unknown.

