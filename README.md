# Overview

This project demonstrates an end-to-end subscriber retention and support
workflow using synthetic Tata Play data. It audits and prepares subscriber and
recharge data, predicts churn, segments subscribers, estimates revenue at risk,
and applies ticket classification and policy retrieval to support retention
decisions. The source generator (`generate_data.py`) and `mock_llm.py` are kept
unmodified.

# Reproduce

Use Python 3.11 or 3.12 from the repository root. Run these commands in order:
each part consumes files produced by the preceding parts. The project virtual
environment is `.venv/` (ignored by Git).

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe generate_data.py
.\.venv\Scripts\python.exe DataFoundation.py
.\.venv\Scripts\python.exe ChurnPrediction.py
.\.venv\Scripts\python.exe PartC.py
.\.venv\Scripts\python.exe PartD.py
.\.venv\Scripts\python.exe copilot.py
```

### macOS or Linux

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python generate_data.py
.venv/bin/python DataFoundation.py
.venv/bin/python ChurnPrediction.py
.venv/bin/python PartC.py
.venv/bin/python PartD.py
.venv/bin/python copilot.py
```

The generator's final output line is:

```text
generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5
```

# Part A — Data foundation

This part audits the generated raw CSVs, cleans them with pandas, writes the
clean tables and SQLite database, and runs the SQL analyses used by later
parts.

`DataFoundation.py` regenerates `data/clean/subscribers.csv`,
`data/clean/recharges.csv`, `data/clean/plans.csv`, and `data/tataplay.db`, then
executes the four statements in `sql/queries.sql`.

## Raw table audit

The percentages below use each raw table's row count as the denominator.
Pandas dtypes and missing counts/percentages are shown for every column.

### `subscribers.csv` — shape: 2,415 rows × 17 columns

| Column | dtype | missing | missing % |
|---|---:|---:|---:|
| subscriber_id | str | 0 | 0.00% |
| city | str | 0 | 0.00% |
| plan_id | str | 0 | 0.00% |
| tenure_months | int64 | 0 | 0.00% |
| age | float64 | 99 | 4.10% |
| payment_mode | str | 116 | 4.80% |
| auto_renew | str | 0 | 0.00% |
| add_on_count | int64 | 0 | 0.00% |
| monthly_recharge_inr | int64 | 0 | 0.00% |
| hours_watched_per_week | float64 | 0 | 0.00% |
| hd_hours_per_week | float64 | 0 | 0.00% |
| sports_hours_per_week | float64 | 0 | 0.00% |
| channels_watched | int64 | 0 | 0.00% |
| support_calls_90d | int64 | 0 | 0.00% |
| closure_request_logged | str | 0 | 0.00% |
| next_cycle_recharge_inr | float64 | 516 | 21.37% |
| churned | int64 | 0 | 0.00% |

Raw checks: 15 exact duplicate rows; 2,400 distinct `subscriber_id`; 6 ages
outside 10–100; 22 distinct city spellings; 6 distinct `auto_renew` spellings.

### `recharges.csv` — shape: 13,055 rows × 6 columns

| Column | dtype | missing | missing % |
|---|---:|---:|---:|
| recharge_id | str | 0 | 0.00% |
| subscriber_id | str | 0 | 0.00% |
| recharge_date | str | 0 | 0.00% |
| amount_inr | str | 0 | 0.00% |
| status | str | 0 | 0.00% |
| channel | str | 0 | 0.00% |

Raw checks: 60 exact duplicate rows; 12,995 distinct `recharge_id`; 366
`amount_inr` entries that are not plain numbers; 6 distinct `status` spellings;
10 rows refer to subscriber IDs absent from the raw subscriber table.

## Cleaning rules and changed values

### Subscribers

- Removed **15** exact duplicate rows, leaving **2,400**.
- Trimmed city whitespace, ignored case, applied the six specified aliases
  (`Bangalore`→`Bengaluru`, `Bombay`→`Mumbai`, `Madras`→`Chennai`,
  `Calcutta`→`Kolkata`, `New Delhi`→`Delhi`, `Hyd`→`Hyderabad`), and
  standardized casing. **892** city values changed.
- Normalized `auto_renew` spellings (including `Y`/`N`) to `Yes`/`No`.
  **695** values changed.
- Set the **6** ages outside 10–100 to missing. The 99 raw blank ages become
  98 after duplicate removal, then 6 invalid ages are made missing: **104**
  missing ages remain. Payment-mode blanks go from 116 raw to **114** after
  duplicate removal. `next_cycle_recharge_inr` blanks go from 516 raw to
  **514** after duplicate removal.
- No missing values were imputed: the missing age, payment-mode, and next-cycle
  recharge values are deliberately retained. Imputation belongs inside Part B's
  training pipeline after the train/test split, so test rows cannot influence
  the values used to impute training data.
- Final city counts: Mumbai **524**, Delhi **436**, Chennai **391**, Bengaluru
  **386**, Hyderabad **262**, Pune **245**, Kolkata **156**. `auto_renew`:
  No **1,355**, Yes **1,045**. Churned: **514** (**21.42%**).

### Recharges and plans

- Removed **60** exact duplicate recharge rows, then removed **10** rows whose
  subscriber is not in the deduplicated subscriber table: **12,985** rows
  remain.
- Lower-cased `status`; **5,099** values changed. Final counts: success
  **11,442**, failed **1,422**, pending **121**.
- Converted `amount_inr` to numeric. Of 366 non-numeric raw amounts, **2** were
  removed with duplicate/orphan rows and **364** surviving values were
  rebuilt from that subscriber's `monthly_recharge_inr`. Actual missing amounts
  are not imputed.
- Parsed all **12,985** `recharge_date` values as dates; **0** nonblank dates
  failed parsing.
- Copied `plans.csv` unchanged. The successful-recharge amount totals
  **INR 6,457,573**.

## SQLite queries and results

The three clean tables are written with `DataFrame.to_sql` to
`data/tataplay.db`. SQL is in `sql/queries.sql`; all revenue calculations below
include only successful recharges.

### Q1 — Revenue by plan

`INNER JOIN` of recharges, subscribers, and plans; revenue is `SUM(amount_inr)`,
average is `AVG(amount_inr)`, and subscribers are counted distinctly.

| Plan | Revenue (INR) | Average recharge (INR) | Subscribers |
|---|---:|---:|---:|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

A pandas `groupby` independently confirms Premium: revenue **INR 1,471,199**,
average **INR 860.35**.

### Q2 — Subscribers who never successfully recharged

The left join and `IS NULL` filter find **76** subscribers; **68** have
`tenure_months = 0`. An `INNER JOIN` keeps only subscribers with a matching
successful-recharge row, so subscribers with none disappear before the result
is formed. Because those 76 have no matching success row, an inner join cannot
reveal them.

### Q3 — Ranking within a city

Totals are ranked within each city with `RANK()`, `DENSE_RANK()`, and
`ROW_NUMBER()`; the row number uses `subscriber_id` to break total ties.

| City | Subscribers with `RANK() = 1` | Subscribers with `ROW_NUMBER() = 1` |
|---|---:|---:|
| Bengaluru | 10 | 1 |
| Chennai | 10 | 1 |
| Delhi | 5 | 1 |
| Hyderabad | 5 | 1 |
| Kolkata | 2 | 1 |
| Mumbai | 6 | 1 |
| Pune | 4 | 1 |

Kolkata's first four rows:

| subscriber_id | total (INR) | RANK | DENSE_RANK | ROW_NUMBER |
|---|---:|---:|---:|---:|
| TP00074 | 6,876 | 1 | 1 | 1 |
| TP00917 | 6,876 | 1 | 1 | 2 |
| TP00143 | 6,582 | 3 | 2 | 3 |
| TP01355 | 6,582 | 3 | 2 | 4 |

Use `ROW_NUMBER() = 1` for one deterministic top spender per city; `RANK()` and
`DENSE_RANK()` include multiple subscribers when the top total is tied.

### Q4 — Running total for TP00010

Successful recharges, ordered by `recharge_date, recharge_id`:

| recharge_id | recharge_date | amount (INR) | running total (INR) |
|---|---|---:|---:|
| R000053 | 2025-10-15 | 498 | 498 |
| R000055 | 2025-12-15 | 498 | 996 |
| R000056 | 2026-01-15 | 498 | 1,494 |
| R000057 | 2026-02-15 | 498 | 1,992 |
| R000058 | 2026-03-13 | 498 | 2,490 |

# Part B — Churn prediction

## Frame the problem
  1) what decision the prediction drives
  - Which subscribers should be contacted first?
  - Who should receive a retention offer?
  - Which subscribers need customer support follow-up?
  - Where should the business spend its retention budget?

  2) who acts and what they do differently?
  - The model's purpose is to help the retention team decide which subscribers to contact first and where to spend retention budget.

  3) The exact target column
  - The target column is the column the ML model tries to predict.
  - For this prediction, the target should represent whether a subscriber leaves or stays which is churned column in subscribers.csv.

  4) Is the target numeric, categorical, or absent?
  - It is numeric: 1 means churned and 0 means stayed.

  5) What does a wrong prediction cost?
  - The instructions give you two business costs:
  - Model mistake	What happened	Cost
    - False Negative (FN)	Subscriber actually leaves, but model predicts they will stay	₹1,200
    - False Positive (FP)	Subscriber would have stayed, but model offers them a retention deal	₹300

  - The model misses a subscriber who eventually leaves. Tata Play loses the assumed revenue.

  - The company spends ₹300 on an offer for someone who would have stayed anyway.

  - Therefore, missing a subscriber who churns is 4 times more expensive than giving an unnecessary retention offer.

## Model training and evaluation

Run the end-to-end feature preparation, validation experiments, model selection,
test evaluation, and artifact export with:

```powershell
.\.venv\Scripts\python.exe ChurnPrediction.py
```

The script reads only the clean subscriber and recharge files. The final model,
selected decision threshold, and test predictions are written to
`outputs/churn_model.joblib`, `outputs/churn_model_threshold.json`, and
`outputs/test_scores.csv`.

## Split and leakage

The target is `churned` (`1` means churned; `0` means stayed). The stratified
60/20/20 split with `random_state=42` produced:

| Set | Rows | Churners |
|---|---:|---:|
| Train | 1,440 | 308 |
| Validation | 480 | 103 |
| Test | 480 | 103 |

Train fits models, validation compares models and selects the cost threshold,
and test is held aside until those choices are fixed and is used only for the
final evaluation.

The data dictionary's `Known when` column identifies
`closure_request_logged` and `next_cycle_recharge_inr` as unavailable at
prediction time, so neither is used by the deployable model. The leakage
experiment used a random forest with `closure_request_logged` treated as
categorical and `next_cycle_recharge_inr` as numeric; its blank values were
left missing for the pipeline's median imputer.

| Validation experiment | Accuracy | Churn F1 |
|---|---:|---:|
| With both leakage columns | 0.983 | 0.961 |
| Without leakage columns | 0.823 | 0.514 |

`closure_request_logged` is recorded while a subscriber is leaving, and
`next_cycle_recharge_inr` is known only after the next cycle, so both reveal
information unavailable when a prediction is needed. Their near-perfect
validation score is therefore leakage, not evidence of a model that can be
shipped; the deployable model excludes them.

## Training-only preprocessing

The numeric pipeline uses median imputation followed by standard scaling; the
categorical pipeline uses most-frequent imputation followed by one-hot
encoding (`handle_unknown="ignore"`). The `ColumnTransformer` is fit on the
training rows only, and the transformed training matrix is checked for any
non-finite values.

| Preprocessing result | Value |
|---|---:|
| Output columns | 31 |
| Learned median `age` | 38.0 |
| Scaler mean for `tenure_months` | 22.65 |
| Full-data `tenure_months` mean (descriptive only) | 22.46 |

The scaler mean differs from the full-data mean because it is learned from the
training partition alone, while the full-data statistic also includes
validation and test subscribers.

## Baselines, simple models, and tree depth

Validation metrics use the churn class (`1`); the baseline always predicts
"stays".

| Model | Validation accuracy | Precision | Recall | Churn F1 | Training accuracy |
|---|---:|---:|---:|---:|---:|
| Always stays | 0.785 | - | - | 0.000 | - |
| Logistic regression (`max_iter=1000`) | 0.833 | 0.646 | 0.495 | 0.560 | - |
| Unrestricted decision tree | - | - | - | 0.459 | 1.000 |
| Random forest (100 trees) | - | - | - | 0.514 | 1.000 |

| Decision-tree `max_depth` | Training accuracy | Validation churn F1 |
|---:|---:|---:|
| 1 | 0.815 | 0.434 |
| 2 | 0.832 | 0.413 |
| 3 | 0.839 | 0.408 |
| 4 | 0.844 | 0.422 |
| 5 | 0.863 | 0.529 |
| 6 | 0.883 | 0.545 |
| 7 | 0.908 | 0.488 |
| 8 | 0.924 | 0.489 |
| 9 | 0.944 | 0.468 |
| 10 | 0.957 | 0.440 |

As depth increases, training accuracy rises while validation F1 peaks at
depth 6 and then falls, showing a widening generalization gap. A greedy tree
keeps making locally useful splits that can fit noise and peculiarities in
training data, so deeper growth does not necessarily improve predictions for
new subscribers.

## Cross-validation tuning

Both `GridSearchCV` searches use five-fold shuffled `StratifiedKFold` with
`random_state=42`, churn F1 scoring, and training rows only. The logistic
regression grid has 5 combinations and 25 fits; the random-forest grid has 45
combinations and 225 fits.

| Model | Best parameters | Mean CV F1 | CV F1 standard deviation |
|---|---|---:|---:|
| Logistic regression | `C=100` | 0.507 | 0.035 |
| Random forest | `max_depth=8`, `max_features=5`, `n_estimators=100` | 0.439 | 0.061 |

Logistic regression is more consistent across folds because its F1 standard
deviation is lower (0.035 vs. 0.061); lower variation makes its expected
performance on similar samples less dependent on which fold was held out.

## Cost-based threshold and final test evaluation

For each tuned model, probabilities on the validation set were evaluated at
thresholds from 0.10 to 0.90 in 0.05 increments using
`INR 1,200 * missed churners + INR 300 * needless offers`.

| Model | Validation threshold | Validation cost |
|---|---:|---:|
| Random forest | 0.30 | INR 53,100 |
| Logistic regression | 0.20 | INR 56,400 |

The random forest was selected using its lower validation cost, before
evaluating either model on the test set. At each model's validation-selected
threshold, test-set results were:

| Model | TN | FP | FN | TP | Accuracy | Precision | Recall | Churn F1 | Cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Random forest | 310 | 67 | 29 | 74 | 0.800 | 0.525 | 0.718 | 0.607 | INR 54,900 |
| Logistic regression | 275 | 102 | 17 | 86 | 0.752 | 0.457 | 0.835 | 0.591 | INR 51,000 |
| No action | - | - | - | - | - | - | - | - | INR 123,600 |
| Offer everybody | - | - | - | - | - | - | - | - | INR 113,100 |

The random forest was chosen because it had the lower validation cost
(INR 53,100 vs. INR 56,400), not because of its test results. It also has
higher test accuracy (0.800 vs. 0.752) and F1 (0.607 vs. 0.591), while logistic
regression has higher recall (0.835 vs. 0.718) and is easier to explain through
signed coefficients. The forest is less transparent, but its ranked feature
importances provide concise global risk drivers for the retention desk. The
selected forest's test cost is 44.4% of the no-action cost, with 0.718 recall
and 0.607 F1, meeting all three acceptance bars.

## Feature interpretation and saved artifacts

The best random forest's top five `feature_importances_` (using the names from
`get_feature_names_out()`) are:

| Feature | Importance |
|---|---:|
| `num__support_calls_90d` | 0.196 |
| `num__recency_days` | 0.091 |
| `num__tenure_months` | 0.082 |
| `num__n_success_6m` | 0.079 |
| `num__hd_hours_per_week` | 0.067 |

Selected logistic-regression coefficients and business readings:

- `num__support_calls_90d`: positive (+1.075); more recent support calls are
  associated with higher churn risk.
- `num__tenure_months`: negative (-0.511); longer tenure is associated with
  lower churn risk.
- `num__n_failed_6m`: positive (+0.211); more failed recharges are associated
  with higher churn risk.

The selected pipeline is saved as `outputs/churn_model.joblib`, and its
validation-selected threshold is saved separately in
`outputs/churn_model_threshold.json`. Reloading the pipeline and applying that
threshold reproduces the original test predictions exactly.
`outputs/test_scores.csv` contains one row per test subscriber with
`subscriber_id`, `churn_probability`, and `churned` (the observed test label).

No imputer, scaler, encoder, or threshold search saw test rows: preprocessing
and grid-search fitting used training rows only, threshold selection used
validation predictions only, and test rows were used only after the model and
threshold were fixed. The order was **train** for fitting, **validation** for
model/threshold selection, then **test** for final evaluation and score export.

# Part C - Segmentation and subscriber value

Run the clustering, spend-model comparison, stability experiment, and retention
priority export with:

```powershell
.\.venv\Scripts\python.exe .\PartC.py
```

## K-means clustering

K-means uses all 2,400 clean subscribers and only `tenure_months`,
`hours_watched_per_week`, and `monthly_recharge_inr`, standardized with
`StandardScaler`. Churn labels are used only to describe the resulting
segments, never to fit the scaler or clusters.

| K | Inertia | Silhouette |
|---:|---:|---:|
| 2 | 3,728.2 | 0.420 |
| 3 | 2,813.0 | 0.346 |
| 4 | 2,193.9 | 0.340 |
| 5 | 1,781.1 | 0.343 |
| 6 | 1,502.5 | 0.344 |
| 7 | 1,292.8 | 0.364 |
| 8 | 1,191.4 | 0.336 |

Inertia cannot increase as K grows because adding centroids lets observations
fit closer to their assigned center, so K=8 will naturally be below K=2.
K=2 has the best silhouette because this metric favors its coarse separation,
but two groups hide useful business differences; neither metric alone captures
the desired actionable segments. K=4 is chosen because it is near the elbow
and separates clear at-risk, premium, established, and value groups that can
receive different treatments.

## Segment profiles and assignment

The highest-spend segment is marked **Premium** and the segment with the
highest churn rate is marked **At-Risk**. Cluster numbers are arbitrary labels
with no inherent order.

| Segment ID | Name / marker | Subscribers | Mean tenure (months) | Mean weekly hours | Mean monthly recharge (INR) | Churn rate | Recommended action |
|---:|---|---:|---:|---:|---:|---:|---|
| 0 | Value Subscribers | 593 | 23.6 | 7.1 | 301.33 | 22.4% | Offer a low-cost plan review or relevant add-on. |
| 1 | Established Subscribers | 543 | 34.2 | 22.2 | 559.73 | 13.4% | Reinforce loyalty and make renewal easy. |
| 2 | Premium | 480 | 34.2 | 33.6 | 942.32 | 10.6% | Protect value with proactive service and a loyalty benefit. |
| 3 | At-Risk | 784 | 6.3 | 14.9 | 513.51 | 32.8% | Prioritize a retention contact and resolve service or payment issues. |

For the new subscriber (4 months, 15 weekly hours, INR 520 monthly recharge),
the fitted scaler transforms the inputs before Euclidean distances are
calculated to all K=4 centroids:

| Segment ID | Segment name | Distance |
|---:|---|---:|
| 3 | At-Risk | 0.153 |
| 0 | Value Subscribers | 1.708 |
| 1 | Established Subscribers | 2.094 |
| 2 | Premium | 3.117 |

The hand-computed nearest centroid is At-Risk (segment 3), and `kmeans.predict`
returns the same segment. `outputs/segments.csv` contains all 2,400
subscribers with `subscriber_id`, `segment_id`, and `segment_name`.

## Collinearity and next-cycle recharge

The Pearson correlation matrix for the engagement features is:

| | `hours_watched_per_week` | `hd_hours_per_week` | `sports_hours_per_week` | `channels_watched` |
|---|---:|---:|---:|---:|
| `hours_watched_per_week` | 1.000 | 0.979 | 0.947 | 0.938 |
| `hd_hours_per_week` | 0.979 | 1.000 | 0.927 | 0.921 |
| `sports_hours_per_week` | 0.947 | 0.927 | 1.000 | 0.891 |
| `channels_watched` | 0.938 | 0.921 | 0.891 | 1.000 |

Pairs above the absolute 0.9 cutoff are hours-HD (0.979), hours-sports
(0.947), hours-channels (0.938), HD-sports (0.927), and HD-channels (0.921).
Sports-channels (0.891) is below the cutoff.

Recharge prediction uses only subscribers with `churned=0` and the seven
specified usage, plan, and support features. The random split produced 1,508
training rows and 378 test rows; each model scales its inputs inside a
pipeline, and Ridge/Lasso alpha selection uses five-fold CV on training rows.

| Model | Best alpha | CV R-squared | Test R-squared | Test MAE (INR) | Test RMSE (INR) |
|---|---:|---:|---:|---:|---:|
| Linear regression | N/A | 0.9941 | 0.9930 | 20.16 | 24.70 |
| Ridge | 0.01 | 0.9941 | 0.9930 | 20.16 | 24.70 |
| Lasso | 0.1 | 0.9941 | 0.9930 | 20.11 | 24.65 |

Lasso's exactly zero coefficients are `tenure_months`,
`hours_watched_per_week`, and `channels_watched`. With correlated inputs,
several features can explain nearly the same variation, so Lasso may keep one
and shrink another redundant feature to zero. Which member it drops is not
proof that the dropped feature has no business relationship with recharge.

Across five 80% training subsamples, the population standard deviation
(`ddof=0`) of the standardized `hours_watched_per_week` coefficient is **1.945**
for linear regression and **0.896** for Ridge (`alpha=30`). The large change
for linear regression shows that individual coefficients can be unstable when
predictors overlap; Ridge regularization makes the coefficient less sensitive
to which correlated observations are sampled.

## Revenue-at-risk priority list

The best Ridge pipeline predicts next-cycle recharge for each of the 480 Part B
test subscribers, including subscribers who actually churned. Revenue at risk
is `churn_probability * predicted_next_recharge_inr`; `churned` in the output
is the observed outcome joined from the clean subscriber table.

The 15 highest-priority subscribers have a combined predicted revenue at risk
of **INR 8,716.53**, and **12 of the 15** actually churned. The complete list is
saved to `outputs/retention_priority.csv` with columns
`subscriber_id`, `churn_probability`, `predicted_next_recharge_inr`,
`revenue_at_risk_inr`, `segment_name`, and `churned`.

This list is built from Part B test-set subscribers whose outcome is already
known, so it illustrates the method and is not a forward-looking evaluation.

# Part D - Support Copilot

Run the offline prompt, extraction, retrieval, and retention-brief workflows
with:

```powershell
.\.venv\Scripts\python.exe .\PartD.py
.\.venv\Scripts\python.exe .\copilot.py
```

`llm_client.py` calls the supplied `mock_llm.post` by default, sends the
configured model/messages/temperature/token limit and bearer/content-type
headers, retries HTTP 429 at most three times with exponential delays, and
raises immediately for other non-200 responses. It warns when the mock reports
`finish_reason="length"`. No real API key is stored in this repository.

To use OpenRouter instead, set `LLM_MODE=live` and
`OPENROUTER_API_KEY` in the environment; the client then uses `requests.post`
with `mock_llm.URL`. For example, in PowerShell set those environment
variables before running the script. No live request was made for these
results; the classifier, extraction, retrieval answers, and briefs below use
the offline mock.

## Client behavior and ticket classification

Each independent client demonstration starts with `mock_llm.reset()` so the
mock's request counter and rate-limit positions are reproducible.

The client demonstrations produced:

| Demonstration | Result |
|---|---|
| Missing Authorization header | HTTP 401 |
| Wrong URL | HTTP 404 |
| `max_tokens=3` | `finish_reason="length"`; client emits a truncation warning |
| "What is my name?" without history | "I do not know your name." |
| Same question with the earlier Asha turn in `messages` | "Your name is Asha." |
| 30 simple calls after reset | 3 rate limits recovered; 33 total `post` calls |

With the same 146 readable tickets, the weak, strong zero-shot, and 13-example
few-shot prompts yielded:

| Prompt | Valid labels | Correct | Accuracy | Rate limits recovered |
|---|---:|---:|---:|---:|
| Weak | 0/146 | 0/146 | 0.00% | 18 |
| Strong zero-shot | 146/146 | 123/146 | 84.25% | 18 |
| Few-shot | 146/146 | 142/146 | 97.26% | 18 |

The few-shot errors were:

| Ticket | True label | Predicted label | Text |
|---|---|---|---|
| T0041 | `plan_change` | `billing` | Subscriber ID TP01253. My last recharge went through fine, now I want to move to the Premium plan. |
| T0094 | `cancellation` | `signal` | I want to cancel my subscription because the picture keeps freezing. |
| T0110 | `signal` | `cancellation` | Subscriber ID TP00447. I do not want to cancel, but there is no signal since last night. |
| T0136 | `signal` | `cancellation` | Subscriber ID TP02248. I do not want to cancel, but there is no signal since last night. Please help. |

All four mention two intents, so examples can cause the secondary topic to
outweigh the customer's primary request. Add contrastive multi-intent examples
and an explicit primary-intent rule, then evaluate on a held-out set of
multi-intent tickets. Chain-of-thought prompting is worth its added token cost
when a task needs multi-step reasoning or evidence reconciliation. It is not
needed for these short label decisions because the few-shot prompt reaches
97.26% accuracy with constrained output.

`outputs/ticket_classification.csv` contains
`ticket_id, true_category, zero_shot, few_shot`.

## Structured extraction

Pydantic converts urgency `"3"` to integer `3`; it rejects urgency `9` with
field `urgency` and error type `less_than_equal`, and category `"refund"` with
field `category` and error type `literal_error`.

| Extraction outcome | Count |
|---|---:|
| Valid on first attempt | 118 |
| Valid after one retry | 28 |
| `manual_review` after retries | 4 |
| First-attempt failures | 32 |
| - Invalid JSON: chatty prose | 12 |
| - Invalid JSON: unreadable `...` tickets | 4 |
| - Valid JSON but schema error: urgency 7 | 6 |
| - Valid JSON but schema error: unsupported category | 10 |

Among the 146 valid records, 31 have `wants_refund=true` and 75 have a null
`subscriber_id`; 23 rate-limited responses were recovered. The four unreadable
tickets are written as `manual_review` rather than stopping the batch or
inventing extracted values; in production they should be routed to a human
agent with the original ticket and failure reason. The output is
`outputs/ticket_extractions.jsonl`.

## Policy retrieval and grounding

Policy text was chunked with 400-character chunks and 60-character overlap,
embedded with
`embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")`,
and stored in an in-memory Chroma collection configured for cosine distance.
Similarity is reported as `1 - distance`.

| Policy file | 400/60 chunks |
|---|---:|
| `cancellation_policy.txt` | 2 |
| `plan_change_policy.txt` | 3 |
| `recharge_and_refund_policy.txt` | 3 |
| `retention_offers_policy.txt` | 3 |
| `technical_support_policy.txt` | 2 |
| **Total** | **13** |

For the 12 answerable policy questions, the correct file appeared in the top
three **12/12** times and was top-1 **12/12** times. Top-1 similarity ranged
from **0.334 to 0.637** (mean **0.514**); the four unanswerable top-1
similarities ranged from **-0.047 to 0.304** (**0.069, -0.047, 0.295, and
0.304**). The keyword baseline was top-1 correct for **9/12** answerable
questions.

Meaning-based embeddings retrieve paraphrases and shared concepts even when
the question and policy use different words, while exact keyword overlap can
miss synonyms and select generic matches. "Is international roaming available
on the mobile app?" comes closest to the rejection boundary (similarity 0.304)
because "mobile app" overlaps policy wording about app issues even though no
roaming policy is present.

The rejection threshold is the midpoint, **0.319**, between the lowest
answerable and highest unanswerable scores; the separation is only **0.030**,
so a borderline result may flip with a different embedding build. At 400/60,
all **12/12** grounded answers contained the expected fact, all **4/4**
unanswerable questions received the exact fallback, and the ungrounded prompt
returned the same invented answer for all 16 questions. Results are saved in
`outputs/rag_eval.csv`.

With 200-character chunks and 30-character overlap, the collection contains
25 chunks; expected facts appeared in the top three chunks for **11/12**
answerable questions, and **8/12** grounded answers contained them. Smaller
chunks can separate a condition or exception from the sentence that gives its
meaning, and the top three results then provide less complete context to the
answering model.

## Retention Copilot

`copilot.py` reads tenure and failed-recharge counts with SQL and calls the
shared `build_feature_table` in `features.py` for the same six-month recharge
features used by Part B. It converts SQLite `None` values to `NaN` before
re-scoring with `outputs/churn_model.joblib`, checks agreement with the saved
probability to four decimal places, and validates every brief and policy source.
All **15/15** briefs were valid and consistent.

| Risk band | Subscribers |
|---|---:|
| High | 14 |
| Medium | 1 |
| Low | 0 |

| Risk/action rule | Briefs |
|---|---:|
| High risk, at least 3 failed recharges: auto-renew setup call and 7-day grace extension | 4 |
| Other High risk, tenure at least 12 months: 15% loyalty discount on next three recharges | 4 |
| Other High risk: free add-on pack for 2 months | 6 |
| Medium or Low risk: no retention offer | 1 |

Every brief cites `retention_offers_policy.txt`; the JSONL records are in
`outputs/retention_briefs.jsonl`.

# Limitations and Next Steps

- The subscriber, recharge, ticket, and policy-evaluation data are synthetic;
  performance and segments may not represent real customer behavior.
- The churn features and label describe a single observation window, so
  seasonality, drift, and longer-term subscriber changes are not evaluated.
- The offline mock is deterministic and does not measure the reliability,
  latency, safety, or cost of a real language model.
- The retention priority list and briefs are built from Part B test subscribers
  whose outcomes are already known; they demonstrate the workflow, not
  forward-looking campaign performance.
- The RAG threshold has only a 0.030 gap between the closest answerable and
  unanswerable examples, so different embeddings or policies could change a
  borderline rejection.
- The next step is to validate the workflow on a temporally separated,
  operational dataset and monitor model, retrieval, and retention outcomes
  before using recommendations with customers.