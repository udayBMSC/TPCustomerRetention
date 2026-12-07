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
6. `python src/part_b_churn.py`. This runs Part B tasks 1–7, writes `outputs/churn_model.joblib`, `outputs/churn_model_meta.json` and `outputs/test_scores.csv`, and prints a PASS/FAIL line for each of its 61 reference checkpoints (the grid searches take about a minute).
7. `python src/part_c_segments.py`. This runs Part C tasks 1–4, writes `outputs/segments.csv` and `outputs/retention_priority.csv`, and prints a PASS/FAIL line for each of its 51 reference checkpoints.
8. `python src/part_d_llm.py`. This runs Part D tasks 1–4 against the offline mock and prints a PASS/FAIL line for every reference checkpoint.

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

### B1. Frame the problem

| question | answer |
|---|---|
| What decision does the prediction drive? | Whether to make a retention offer to a subscriber before the April 2026 cycle. |
| Who acts, and what do they do differently? | The retention desk. It contacts flagged subscribers with the offer that the Retention Offers Policy allows, and leaves the others alone instead of discounting everyone. |
| Exact target column | `churned` (1 = cancelled in April 2026, 0 = stayed). |
| Number, category or absent? | A category: binary classification (0 / 1). |
| What does a wrong prediction cost? | Missing a subscriber who then leaves (false negative) costs **INR 1,200** in lost revenue. Offering a retention deal to a subscriber who would have stayed (false positive) costs **INR 300**. A miss is 4 times as expensive, so the alert threshold should later be chosen by cost, not left at 0.5. |

**Class balance:** 514 of 2,400 subscribers churned (**21.42%**); 1,886 stayed (78.58%). The classes are imbalanced, so accuracy alone is misleading: a model that always predicts "stays" is 78.6% accurate and catches no churners. Later tasks therefore report precision, recall, F1 and cost for the churn class.

### B2. Modelling table, split and leakage

**(a) Modelling table.** Three recharge features are computed from the clean recharges as of 2026-03-31 and joined to each subscriber in `src/features.py` (shared with `copilot.py`):

- `n_success_6m`: the number of successful recharges.
- `n_failed_6m`: the number of failed recharges.
- `recency_days`: days from 2026-03-31 to the last successful recharge.

Subscribers with no recharge rows get 0 for both counts. `recency_days` is left missing for the **76** subscribers with no successful recharge; it is imputed later, inside the pipeline. The features are 12 numeric (`tenure_months, age, add_on_count, monthly_recharge_inr, hours_watched_per_week, hd_hours_per_week, sports_hours_per_week, channels_watched, support_calls_90d, n_success_6m, n_failed_6m, recency_days`) and 4 categorical (`city, plan_id, payment_mode, auto_renew`).

**(b) Split.** First 20% is held out as the test set (`test_size=0.2, stratify=y, random_state=42`). The rest is split into train and validation (`test_size=0.25, stratify=y_rest, random_state=42`).

| set | rows | churners | purpose |
|---|---|---|---|
| train | 1,440 | 308 | Fit the preprocessing and every model, including the cross-validated grid searches. |
| validation | 480 | 103 | Compare models, choose the alert threshold and pick the final model. |
| test | 480 | 103 | Used once, at the very end, after every choice is fixed, to give an unbiased estimate of real performance. |

**(c) Leakage.** The data dictionary's *Known when* column rules out two columns. `closure_request_logged` is recorded while the subscriber is leaving, in the label window. `next_cycle_recharge_inr` is known only after the next cycle completes, and it is blank exactly when the subscriber left. Neither exists on 31 March, so neither may be a feature.

To prove the damage, `RandomForestClassifier(n_estimators=100, random_state=42)` was trained with and without the two columns. `closure_request_logged` was treated as categorical. `next_cycle_recharge_inr` was treated as numeric, with its blanks left missing for the pipeline's median imputer.

| random forest | validation accuracy | validation churn F1 |
|---|---|---|
| with the two leakage columns | 0.983 | 0.961 |
| without them (honest features) | 0.823 | 0.514 |

The leaky score comes from columns that only exist because the subscriber already left: a closure request is logged for almost every leaver, and a blank next-cycle recharge means "left". At prediction time on 31 March neither column has a value, so the shipped model would lose its main signal, and its real performance would be unknown and far below 0.96.

### B3. Preprocessing without leakage

One `ColumnTransformer`, fitted on the 1,440 training rows only:

- numeric columns (12): `SimpleImputer(strategy="median")` then `StandardScaler()`
- categorical columns (4): `SimpleImputer(strategy="most_frequent")` then `OneHotEncoder(handle_unknown="ignore")`

Every later model is a `Pipeline(prep → model)`, so the preprocessing is always refitted on the training rows and only applied to validation and test.

| learned statistic | value |
|---|---|
| output columns | **31** (12 numeric + 7 city + 6 plan_id + 4 payment_mode + 2 auto_renew) |
| median `age` learned by the imputer | **38.0** |
| mean `tenure_months` learned by the scaler (training rows) | **22.65** |
| mean `tenure_months` on the full data (2,400 rows) | 22.46 |

The two means differ because the scaler saw only the training rows. That is intended: the validation and test rows had no influence on the statistics used to transform them. The code also asserts that no missing value remains after the transform on the training, validation and test sets (0 in each).

### B4. Baseline, simple models and overfitting (validation set)

| model | train accuracy | val accuracy | val precision | val recall | val churn F1 |
|---|---|---|---|---|---|
| majority class (always "stays") | 0.786 | **0.785** | 0.000 | 0.000 | **0.000** |
| LogisticRegression(max_iter=1000) | 0.833 | **0.833** | **0.646** | **0.495** | **0.560** |
| DecisionTreeClassifier (unrestricted) | **1.000** | 0.750 | 0.429 | 0.495 | **0.459** |
| RandomForestClassifier(n_estimators=100) | **1.000** | 0.823 | 0.625 | 0.437 | **0.514** |

The baseline is 78.5% accurate yet catches no churners, which is why accuracy alone is not the yardstick here. The unrestricted tree and forest both score 100% on the rows they were trained on but much lower on validation.

**Decision-tree `max_depth` sweep**

| max_depth | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| train accuracy | 0.815 | 0.832 | 0.839 | 0.844 | 0.863 | 0.883 | 0.908 | 0.924 | 0.944 | 0.957 |
| val churn F1 | 0.434 | 0.413 | 0.408 | 0.422 | 0.529 | **0.545** | 0.488 | 0.489 | 0.468 | 0.440 |

Validation F1 is best at depth 6. After that, training accuracy keeps rising while validation F1 falls, and the widening gap shows the extra depth is memorising the training rows instead of learning patterns that hold for new subscribers. A greedy tree overfits because at every node it takes whichever split best separates the training rows in front of it, never revisiting earlier splits. Left unrestricted, it keeps splitting until each leaf is pure, fitting noise and individual subscribers.


### B5. Tuning with cross-validation

`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` and `GridSearchCV(scoring="f1")`, run on the 1,440 training rows only:

- logistic regression over C ∈ {0.01, 0.1, 1, 10, 100}: 5 combinations, 25 fits
- random forest over n_estimators ∈ {50, 100, 150}, max_depth ∈ {3, 4, 5, 6, 8} and max_features ∈ {3, 4, 5}: **45 combinations × 5 folds = 225 model fits**, plus one refit of the best setting on all training rows

| C | 0.01 | 0.1 | 1 | 10 | 100 |
|---|---|---|---|---|---|
| mean CV F1 | 0.415 | 0.500 | 0.503 | 0.505 | **0.507** |

| model | best parameters | best mean CV F1 | std across folds |
|---|---|---|---|
| logistic regression | C = 100 | **0.507** | **0.035** |
| random forest | max_depth = 8, max_features = 5, n_estimators = 100 | **0.439** | **0.061** |

Logistic regression is the more consistent model. Its spread across folds is about half the forest's, and every C ≥ 0.1 lands within 0.01 of the best. This matters because a model whose score swings from fold to fold could look good or bad on a single validation split purely by chance, so a low spread makes its estimate more trustworthy before the threshold and model choice in the next task.

### B6. Alert threshold by cost, then one evaluation on the test set

For each tuned model, the churn probabilities on the **validation** set were tested at every threshold from 0.10 to 0.90 in steps of 0.05. The cost of a threshold is 1,200 × missed churners + 300 × needless offers.

| threshold | 0.10 | 0.15 | 0.20 | 0.25 | **0.30** | 0.35 | 0.40 | 0.45 | 0.50 |
|---|---|---|---|---|---|---|---|---|---|
| random forest cost (INR) | 76,800 | 63,600 | 55,800 | 54,300 | **53,100** | 58,800 | 58,200 | 66,000 | 75,600 |
| logistic regression cost (INR) | 65,400 | 61,200 | **56,400** | 60,600 | 61,500 | 62,400 | 63,900 | 66,600 | 72,300 |

Above 0.50 the cost keeps rising for both models; the full curve up to 0.90 is printed by the script.

On our own validation curve, the cheapest threshold is **0.30 for the random forest (INR 53,100)** and **0.20 for logistic regression (INR 56,400)**. These are within the brief's accepted ±0.10 and ±INR 5,000. The default 0.5 would cost 42% more for the forest and 28% more for logistic regression, because a missed churner costs four times a needless offer.

Only after the thresholds and the model choice were fixed was the test set scored, once:

| model (threshold) | TN | FP | FN | TP | precision | recall | F1 | cost (INR) |
|---|---|---|---|---|---|---|---|---|
| random forest (0.30) | 310 | 67 | 29 | 74 | 0.525 | 0.718 | 0.607 | **54,900** |
| logistic regression (0.20) | 275 | 102 | 17 | 86 | 0.457 | 0.835 | 0.591 | 51,000 |
| policy: no action | – | – | 103 | 0 | – | 0.000 | – | 123,600 |
| policy: offer everybody | 0 | 377 | – | – | – | 1.000 | – | 113,100 |

**Selected model: the random forest at threshold 0.30.** It has the lower validation cost (INR 53,100 against 56,400), and validation is where this choice must be made. Logistic regression happens to be cheaper on the test set, but switching because of that would turn the test set into a second validation set and leave no honest estimate. The forest is harder to explain than logistic regression's signed coefficients. Its feature importances (B7) still point to drivers the retention desk already understands: support calls, days since the last successful recharge, and tenure. If explainability became the deciding factor, logistic regression is a close, well-understood fallback, only INR 3,300 more expensive on validation and more stable across folds.

On the test set the selected model clears all three bars. Its cost of INR 54,900 is **44.4%** of the no-action cost (bar: at most 60%, INR 74,160). Its recall is **0.718** (bar: at least 0.55) and its F1 is **0.607** (bar: at least 0.50).

### B7. Explain, persist and score

**(a) What drives churn.** Random forest, top five `feature_importances_`, with names from `get_feature_names_out()`:

| feature | importance | business reading |
|---|---|---|
| num__support_calls_90d | **0.196** | Repeated calls to support are the strongest warning sign of an unhappy subscriber. |
| num__recency_days | **0.091** | A long gap since the last successful recharge means the subscriber is already drifting away. |
| num__tenure_months | **0.082** | New subscribers leave far more often than long-standing ones. |
| num__n_success_6m | 0.079 | Fewer successful recharges in six months means a weaker payment habit. |
| num__hd_hours_per_week | 0.067 | Heavy HD viewing means engagement, and engaged subscribers stay. |

Logistic regression (C = 100), signed coefficients on standardised and one-hot features:

| feature | coefficient | sign | business reading |
|---|---|---|---|
| support_calls_90d | +1.075 | + | Each extra support call raises the odds of leaving. |
| tenure_months | −0.511 | − | Longer tenure lowers the risk: loyalty builds over time. |
| n_failed_6m | +0.211 | + | Failed recharges push subscribers out, which is why the offers policy gives them an auto-renew setup call. |
| recency_days | +0.273 | + | The longer since the last successful payment, the riskier the subscriber. |
| auto_renew = Yes | −1.324 | − | Auto-renew is the strongest protective factor; switching subscribers to it is a cheap retention lever. |

**(b) Persist.** The selected pipeline (preprocessing + random forest) is saved with `joblib.dump` to `outputs/churn_model.joblib`. Its threshold of 0.30 is stored next to it in `outputs/churn_model_meta.json`. After reloading with `joblib.load`, it reproduces all 480 test probabilities and predictions exactly, checked with `np.array_equal`.

**(c) Score.** `outputs/test_scores.csv` has one row per test subscriber (480 rows) with the columns `subscriber_id, churn_probability, churned`.

**(d) No test leakage.** No imputer, scaler, encoder or threshold search saw a test row. Every one was fitted inside the pipeline on the training rows, or chosen on the validation rows. The three sets were used in this order:

1. **train** (1,440 rows): fit the preprocessing and every model, and run the 5-fold cross-validated grid searches (B3–B5).
2. **validation** (480 rows): leakage experiment, model comparison, depth sweep, cost curve, threshold and model choice (B2, B4, B6).
3. **test** (480 rows): scored once, with the two tuned models at their validation-chosen thresholds, after every choice was fixed. Then `test_scores.csv` was written (B6, B7).

## Part C

Script: [src/part_c_segments.py](src/part_c_segments.py).

### C1. K-means

The three columns `tenure_months`, `hours_watched_per_week` and `monthly_recharge_inr` of all 2,400 clean subscribers were standardised with `StandardScaler`. `KMeans(n_clusters=K, n_init=10, random_state=42)` was then fitted for every K from 2 to 8.

| K | inertia | drop vs K−1 | silhouette |
|---|---|---|---|
| 2 | 3,728.2 | – | **0.420** |
| 3 | 2,813.0 | 24.5% | 0.346 |
| 4 | 2,193.9 | 22.0% | 0.340 |
| 5 | 1,781.1 | 18.8% | 0.343 |
| 6 | 1,502.5 | 15.6% | 0.344 |
| 7 | 1,292.8 | 14.0% | 0.364 |
| 8 | 1,191.4 | 7.8% | 0.336 |

**Reading the elbow.** Each extra cluster buys a smaller drop in inertia. The drops shrink from 24.5% and 22.0% (K = 3, 4) to 18.8% and 15.6% (K = 5, 6), so the curve bends gently between K = 3 and K = 5 rather than at one sharp point. Silhouette is almost flat across K = 3–6 (0.340–0.346).

**Chosen K = 4.** It sits inside the bend, gives up nothing in silhouette against K = 3 or K = 5, and produces four segments the retention desk can tell apart and act on differently: premium heavy viewers, loyal mainstream, budget light viewers, and new subscribers at risk. K = 3 merges the budget and mainstream subscribers, who need different actions. K = 5 splits the new subscribers into two groups that would get the same action.

K = 8 always has lower inertia than K = 2 because adding centroids can only bring each point closer to its nearest centre, and inertia keeps falling until every point is its own cluster. K = 2 has the best silhouette here because the data has one very clear divide, short-tenure new subscribers against everyone else, so two large, well-separated groups score high. Neither fact alone picks K: inertia always rewards more clusters, while silhouette rewards coarse splits that are too blunt to drive different retention actions.

### C2. Profile, name and assign (K = 4)

| segment_id | name | size | mean tenure (months) | mean weekly hours | mean monthly recharge (INR) | churn rate | recommended action |
|---|---|---|---|---|---|---|---|
| 0 | Budget Light Viewers | 593 | 23.6 | 7.1 | 301 | 22.4% | Keep it cheap and simple: push auto-renew on UPI and offer a lower-priced pack instead of cancellation. |
| 1 | Loyal Mainstream | 543 | 34.2 | 22.2 | 560 | 13.4% | Grow value: suggest an HD upgrade or one add-on pack that matches their viewing. |
| 2 | **Premium** Bingers | 480 | 34.2 | 33.6 | **942** | 10.6% | Protect the relationship: priority technician slots and early access to new sports and HD content. |
| 3 | **At-Risk** Newcomers | 784 | 6.3 | 14.9 | 514 | **32.8%** | Onboard actively: a welcome call in the first 3 months, auto-renew setup, and fast fixes for failed recharges. |

- **Premium** is the segment with the highest mean monthly recharge (INR 942). **At-Risk** is the one with the highest churn rate (32.8%); it holds the newest subscribers, with a mean tenure of 6.3 months.
- The `churned` label was used only to describe the segments after clustering, never to build them.
- **Cluster numbers 0–3 are only labels with no order.** Segment 3 is not "more" than segment 0, and another run or library build may number the same groups differently. The names are assigned from each segment's profile, not from its number.

**Assigning a new subscriber by hand** (tenure 4 months, 15 hours per week, monthly recharge INR 520):

1. Scale with the fitted scaler, z = (x − mean) / scale. The means are 22.46, 18.36 and 557.30; the scales are 15.30, 10.41 and 261.05. This gives z = **[−1.206, −0.323, −0.143]**.
2. Compute the Euclidean distance from z to every centroid:

| segment | distance |
|---|---|
| 3 At-Risk Newcomers | **0.153** |
| 0 Budget Light Viewers | 1.708 |
| 1 Loyal Mainstream | 2.094 |
| 2 Premium Bingers | 3.117 |

3. The nearest centroid is **segment 3, At-Risk Newcomers**, at 0.153; the next nearest is 1.708. `kmeans.predict` also returns segment 3, so the hand computation **agrees** with scikit-learn. A new, mid-priced subscriber looks exactly like the group that churns most, so they should get the onboarding action.

`outputs/segments.csv` holds `subscriber_id, segment_id, segment_name` for all 2,400 subscribers.

### C3. Collinearity, and a spend model with Ridge and Lasso

**(a) Collinearity.** Correlation matrix of the four viewing columns, over all 2,400 subscribers:

| | hours_watched_per_week | hd_hours_per_week | sports_hours_per_week | channels_watched |
|---|---|---|---|---|
| hours_watched_per_week | 1.000 | 0.979 | 0.947 | 0.938 |
| hd_hours_per_week | 0.979 | 1.000 | 0.927 | 0.921 |
| sports_hours_per_week | 0.947 | 0.927 | 1.000 | 0.891 |
| channels_watched | 0.938 | 0.921 | 0.891 | 1.000 |

Five pairs have |r| > 0.9:

- hours–HD **0.979**
- hours–sports **0.947**
- hours–channels **0.938**
- HD–sports **0.927**
- HD–channels **0.921**

Sports–channels (0.891) falls just below the line. All four columns measure essentially the same thing: how much the subscriber watches.

**(b) Spend model.** The model predicts `next_cycle_recharge_inr` for stayers only (`churned = 0`, 1,886 subscribers), using seven features: `monthly_recharge_inr, tenure_months, hours_watched_per_week, hd_hours_per_week, sports_hours_per_week, channels_watched, support_calls_90d`. The data was split with `train_test_split(test_size=0.2, random_state=42)` into **1,508 train / 378 test** rows. Each pipeline is `StandardScaler` followed by the model. Each regularised model's alpha was chosen with `GridSearchCV(cv=5, scoring="r2")` over {0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100} on the training rows.

| model | best alpha | CV R² | test R² | test MAE (INR) | test RMSE (INR) |
|---|---|---|---|---|---|
| LinearRegression | – | 0.9941 | **0.993** | 20.16 | 24.70 |
| Ridge | **0.01** | 0.9941 | **0.993** | 20.16 | 24.70 |
| Lasso(max_iter=10000) | **0.1** | 0.9941 | **0.993** | 20.11 | 24.65 |

All three models explain 99.3% of the variance and miss by about INR 20 on average. Next month's spend is almost fully determined by the current plan price plus HD and sports viewing.

**(c) Lasso removes features.** Coefficients on standardised features:

| feature | LinearRegression | Ridge | Lasso |
|---|---|---|---|
| monthly_recharge_inr | 269.902 | 269.898 | 269.600 |
| tenure_months | 0.008 | 0.008 | **0** |
| hours_watched_per_week | −5.194 | −5.182 | **0** |
| hd_hours_per_week | 33.833 | 33.826 | 30.980 |
| sports_hours_per_week | 25.160 | 25.158 | 23.867 |
| channels_watched | 0.981 | 0.981 | **0** |
| support_calls_90d | −1.026 | −1.026 | −0.931 |

Lasso sets three coefficients exactly to zero: `tenure_months`, `hours_watched_per_week` and `channels_watched`. Total hours and channels are 0.92–0.98 correlated with HD and sports hours, so once those two are in the model the redundant columns add almost no extra fit. The L1 penalty therefore drops them, because paying the penalty for two features that carry the same signal buys nothing in accuracy. Tenure is zeroed for a different reason: it simply has no effect on spend.

**(d) Stability experiment.** Five random 80% subsamples of the training rows were drawn (`X_train.sample(frac=0.8, random_state=k)`, k = 0–4). On each, a `StandardScaler + LinearRegression` pipeline and a `StandardScaler + Ridge(alpha=30)` pipeline were refitted. The table shows the coefficient of `hours_watched_per_week` on standardised data:

| k | 0 | 1 | 2 | 3 | 4 | population std (ddof=0) | sample std (ddof=1) |
|---|---|---|---|---|---|---|---|
| LinearRegression | −5.731 | −1.712 | −4.839 | −7.736 | −4.733 | **1.945** | 2.175 |
| Ridge(alpha=30) | 13.260 | 15.554 | 13.581 | 13.024 | 13.786 | **0.896** | 1.001 |

The main figure is the population standard deviation (`np.std`, ddof=0): **1.95 for linear regression against 0.90 for Ridge**, so Ridge's coefficient is clearly more stable. The two models even disagree on its sign.

When features are strongly correlated, an individual coefficient cannot be trusted. The data cannot tell the correlated columns apart, so their weights trade off against each other from sample to sample while the predictions hardly change. Read such coefficients as a group, or use regularisation such as Ridge, before telling the business that "watching more hours lowers spend".

### C4. Revenue at risk

For the 480 test subscribers of Part B:

**revenue_at_risk_inr = churn_probability × predicted_next_recharge_inr**

- `churn_probability` comes from `outputs/test_scores.csv`, scored by the selected random forest.
- `predicted_next_recharge_inr` comes from the best Ridge pipeline of C3 (alpha 0.01). It is predicted for every test subscriber, including those who left.

The 15 subscribers with the highest revenue at risk are written to `outputs/retention_priority.csv`:

| subscriber_id | churn probability | predicted next recharge (INR) | revenue at risk (INR) | segment | churned |
|---|---|---|---|---|---|
| TP00798 | 0.818 | 973.56 | 796.00 | Premium Bingers | 1 |
| TP02346 | 0.727 | 1,012.07 | 735.80 | Premium Bingers | 1 |
| TP02228 | 0.583 | 1,194.10 | 695.89 | Premium Bingers | 1 |
| TP00923 | 0.532 | 1,298.76 | 690.81 | Premium Bingers | 1 |
| TP00986 | 0.705 | 908.66 | 640.20 | At-Risk Newcomers | 1 |
| TP00453 | 0.576 | 1,037.07 | 597.15 | At-Risk Newcomers | 1 |
| TP00061 | 0.689 | 866.39 | 596.67 | At-Risk Newcomers | 1 |
| TP01620 | 0.653 | 893.39 | 583.63 | At-Risk Newcomers | 1 |
| TP00188 | 0.657 | 784.09 | 515.33 | Loyal Mainstream | 1 |
| TP02317 | 0.443 | 1,116.05 | 494.27 | Premium Bingers | 1 |
| TP01548 | 0.366 | 1,320.75 | 483.71 | Premium Bingers | 0 |
| TP01015 | 0.402 | 1,195.13 | 480.60 | Premium Bingers | 0 |
| TP00834 | 0.651 | 726.82 | 473.37 | At-Risk Newcomers | 1 |
| TP00447 | 0.443 | 1,059.25 | 469.76 | At-Risk Newcomers | 0 |
| TP02113 | 0.745 | 621.59 | 463.35 | Loyal Mainstream | 1 |

- **Total revenue at risk of these 15: INR 8,716.53.** The figure for all 480 test subscribers is INR 63,005.13, so the top 3% hold 14% of it.
- **12 of the 15 actually churned** (the bar is at least 9), against a base rate of about 21%.
- Ranking by revenue at risk instead of probability alone moves high-value subscribers up. Seven of the 15 are Premium Bingers and six are At-Risk Newcomers. TP01548, for example, has a churn probability of only 0.37 but the highest predicted recharge (INR 1,321).
- This list is built from test-set subscribers whose outcome is already known, so it illustrates the method; it is not a forward-looking evaluation of what the list would catch next month.

## Part D

Files: [llm_client.py](llm_client.py) (the only route to the chat API) and [src/part_d_llm.py](src/part_d_llm.py) (tasks 1–4).

### D1. A reliable client for the chat API

`call_llm(messages, temperature=0.0, max_tokens=300)` in `llm_client.py` handles every model call in the project:

- **Request:** it builds the `Authorization: Bearer …` and `Content-Type: application/json` headers and the payload (`model "openai/gpt-4o-mini"`, `messages`, `temperature`, `max_tokens`), then calls `mock_llm.post(mock_llm.URL, headers=…, json=…)` by default.
- **Success:** it returns the text only on status **200**.
- **429 (rate limited):** it retries at most 3 times, waiting `BASE_DELAY × 2**n` seconds before retry n (n = 0, 1, 2; `BASE_DELAY = 0.05`, so 0.05 s, 0.10 s, 0.20 s). If the response is still 429 after the third retry, it raises an error.
- **400, 401, 404 or any other status:** it raises `LLMError` immediately, with the status code and the server's message, and does not retry. Repeating a bad request, a missing key or a wrong URL cannot succeed.
- **`finish_reason == "length"`:** the client issues a warning that the reply was cut off at `max_tokens` and counts it, so a truncated answer is never silently mistaken for a complete one.
- Every function has a docstring. `STATS` counts the calls to `post`, rate-limited responses and recoveries for the current run.

**Real endpoint by configuration only.** Set the environment variable `LLM_MODE=live` and `OPENROUTER_API_KEY=<your key>`. The same `call_llm` then sends the same payload with `requests.post` to `https://openrouter.ai/api/v1/chat/completions`. Keep the key in a `.env` file, which `.gitignore` excludes. The code never contains a key, and no script in this repository makes a live call; with `LLM_MODE` unset, everything runs offline against `mock_llm.py`.

**Demonstrations** (`mock_llm.reset()` before each):

| demonstration | result |
|---|---|
| (a) request with no Authorization header | **401** `Missing or invalid Authorization header`. One call to `post`, no retry. |
| (a) request to a wrong URL | **404** `Not Found`. One call to `post`, no retry. |
| (b) `max_tokens=3` | text `"I am"`, `finish_reason = "length"`, and the client warns that the reply was cut off |
| (c) `"What is my name?"` on its own | `I do not know your name.` |
| (c) `"My name is Asha."` + an assistant reply + `"What is my name?"` in one messages list | `Your name is Asha.` |
| (d) 30 simple calls in a loop | **3** rate-limited responses (calls 9, 18 and 27), all 3 recovered by the retry, **33** calls to `post` in total |

Demonstration (c) shows that the model has no memory between requests. It can "remember" a name only because the earlier turns were sent again inside the same `messages` list, so a chat application has to resend the conversation history with every call.

### D2. Prompt design and few-shot classification

The classifier is a LangChain chain:

```python
ChatPromptTemplate.from_messages([("system", <system prompt>), ("human", "{ticket}")]) | llm_runnable | StrOutputParser()
```

`llm_runnable` (in `llm_client.py`) is a plain Python function. It takes the prompt value, turns `.to_messages()` into API dictionaries (`.type` system / human / ai → role system / user / assistant), calls `call_llm` and returns the text. The chain runs on the **146 readable tickets** (the four `...` tickets are dropped), with `mock_llm.reset()` before each of the three runs.

The three system prompts:

- **weak:** `TICKET CLASSIFIER. Classify the ticket.`
- **strong zero-shot:** the `TICKET CLASSIFIER` marker, a role ("support-desk assistant for a satellite TV and broadband provider"), the task (assign exactly one category), exactly the four allowed labels (`billing, signal, plan_change, cancellation`), the instruction to respond with **only the label** and nothing else, and the constraint *do not create new labels*.
- **few-shot:** the strong prompt plus the 13 examples from `few_shot_examples.csv`, each written as a `Ticket: <text>` line followed by a `Label: <label>` line.

| prompt | valid labels (of 146) | correct | accuracy | rate-limited calls recovered |
|---|---|---|---|---|
| weak | **0** | 0 | 0.00% | 18 |
| strong zero-shot | **146** | **123** | **84.25%** | 18 |
| few-shot | **146** | **142** | **97.26%** | 18 |

The weak prompt never returns a bare label. It answers in a sentence, for example *"This looks like a cancellation ticket because the customer mentions cancel."*, which no program can use directly. Spelling out the allowed labels and asking for only the label makes every output valid. The examples then fix most of the remaining mistakes. `outputs/ticket_classification.csv` holds `ticket_id, true_category, zero_shot, few_shot` for the 146 tickets.

**The four tickets few-shot still gets wrong:**

| ticket | text | true | few-shot |
|---|---|---|---|
| T0041 | … My last recharge went through fine, now I want to move to the Premium plan. | plan_change | billing |
| T0094 | I want to cancel my subscription because the picture keeps freezing. | cancellation | signal |
| T0110 | … I do not want to cancel, but there is no signal since last night. | signal | cancellation |
| T0136 | … I do not want to cancel, but there is no signal since last night. Please help. | signal | cancellation |

**What they have in common:** each mentions two intents, the real request plus a second topic in passing. In T0041 it is a recharge, in T0094 a freezing picture, and in T0110 and T0136 the word *cancel* used in a negation. The classifier is pulled toward the side topic.

**How to fix them:** add few-shot examples of exactly these mixed tickets, each labelled by the customer's main request, including one negated cancellation ("I do not want to cancel, but…" → signal). Then tell the prompt to label the action the customer asks for and to ignore topics that are only mentioned or negated. Tickets that still mention two intents could also be routed to a person.

**When chain-of-thought is worth it:** asking the model to reason step by step pays for its extra tokens when the answer needs several steps. One example is applying the retention-offer rule to a subscriber's risk band, tenure and failed recharges. Another is untangling a long ticket with several requests. It is not needed here: each ticket is one short sentence with a single dominant intent, and good examples already reach 97% accuracy. Reasoning would multiply the output tokens per ticket, add cost and delay across thousands of tickets, and produce text that has to be stripped away before the label can be read.

## Limitations and Next Steps

- Part A: amounts that arrive as text are rebuilt from the subscriber's current `monthly_recharge_inr`. If a plan changed in the middle of the window, this would mis-state the older amounts. Here the digits in the text match in all 364 cases.
- Part A: impossible ages become missing rather than being corrected. The true age is unknown.

