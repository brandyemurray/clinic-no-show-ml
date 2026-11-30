# Clinic No-Show Predictor: the full ML lifecycle on Snowflake

A fictional ambulatory network, **Cedar Valley Medical Group** (12 clinics), loses about one appointment in five to no-shows. Each clinic's front desk can make about **6 reminder calls a day**. This project builds a model that decides *who to call first*, then follows it past the demo: registry, daily scoring, monitoring, a real-world shift that breaks it in a quiet way, and a retrain with a promotion decision made before looking at the results.

> All data is synthetic: no real patients, clinics or outcomes.

## The lifecycle

| Stage | What happens | Where |
|---|---|---|
| Data | 201,697 appointments, Jan 2025 – Oct 2026. Prior visit history uses only earlier appointments (no leakage). | `generator/` |
| Features | One feature view shared by training, scoring and monitoring | `snowflake/02_features.sql` |
| Baseline | A simple rule: call patients with past no-shows first | notebook cell 2 |
| Train + evaluate | XGBoost v1 on 2025, tested on Q1 2026, measured the way the clinic uses it: calls per day | notebook cell 2 |
| Fairness | Payer (e.g., Medicaid) is **not** a feature; performance is checked across payer groups | notebook cell 3 |
| Register | Snowflake Model Registry, version V1, with metrics attached | notebook cell 4 |
| Serve | Daily batch scoring through the registered model → `ML.SCORES` | notebook cell 5 |
| Monitor | Input drift (PSI), monthly AUC, and **calibration by segment** | `snowflake/04_monitoring.sql` |
| Retrain + decide | V2 vs V1 (champion/challenger) with a promotion rule written down first | notebook cells 7–8 |
| Document | Model card | `docs/model_card.md` |

## Results (seed 11, run end to end in Snowflake on Nov 30, 2026)

**The model earns its place.** On the Q1 2026 holdout (18.9% no-show rate):

| | AUC | No-shows caught by each clinic's 6 calls/day |
|---|---|---|
| Random calls | 0.50 | 18.9% of calls reach a likely no-show |
| Baseline rule (past no-shows first) | 0.725 | 42.8% precision · 38.5% of all no-shows |
| **XGBoost v1** | **0.769** | **49.6% precision · 44.6% of all no-shows** |

Same staff time, about 16% more no-shows reached than the rule.

**Fairness check.** Payer isn't an input, and the model ranks all payer groups about equally well (AUC 0.74–0.78). It slightly under-predicts for Medicaid and self-pay patients (predicted 22% vs actual 24–26%), which is noted in the model card as something to watch.

**Then the world changed.** On July 1, 2026, the network switched reminder vendors and a provider shortage pushed appointments out. No-shows jumped from ~19% to ~28%.

| Month | Actual | Predicted (v1) | AUC | Lead-time drift (PSI) | Telehealth: predicted vs actual |
|---|---|---|---|---|---|
| 2026-06 | 18.9% | 19.3% | 0.772 | below 0.25 (no alert) | 16.3% vs 15.4% |
| 2026-07 | 27.9% | 26.9% | 0.750 | **0.376** | **24.5% vs 35.0%** |
| 2026-10 | 28.8% | 28.3% | 0.738 | **0.364** | **25.0% vs 34.3%** |

**The lesson: the loudest alarm wasn't the one that mattered.**
- Input drift on lead time was major (PSI ~0.37, where 0.25 is "major"). But lead time is a model feature, so the model *adjusted*: overall predicted vs actual stayed within about a point.
- The real damage was hidden in one segment. Telehealth no-shows rose in a way no input could explain, and the model under-predicted them by about 10 points. Those patients quietly dropped down the call list. Only the **segment calibration** check caught it.

**Retrain and decide.** The promotion rule, written before seeing results: promote V2 only if AUC improves **and** the telehealth gap shrinks. On Sep–Oct 2026:

| | AUC | Call precision | Telehealth gap |
|---|---|---|---|
| V1 (champion) | 0.739 | 60.4% | −8.1 pts |
| V2 (challenger, trained through Aug 2026) | **0.752** | **62.0%** | **−6.3 pts** |

V2 was promoted. It didn't fully close the telehealth gap, because only two months of post-change data existed. The recommendation is in the model card: retrain monthly until the gap is under 3 points, and ask the clinics what changed for telehealth (a feature the model doesn't have yet).

## Screenshots from the Snowflake run

**The model beats the rule** (notebook cell 2):

![Holdout metrics: AUC 0.769 vs 0.725 for the rule; calls precision 49.6% vs 42.8%; recall 44.6% vs 38.5%](docs/images/baseline-vs-model.png)

**Fairness by payer** (payer is not a model input):

![Payer table: commercial, Medicaid, Medicare and self-pay with AUC between 0.74 and 0.78](docs/images/fairness-by-payer.png)

**Registered in the Snowflake Model Registry:**

![NO_SHOW_MODEL logged to CLINIC_ML.ML with default version V1](docs/images/registry-v1.png)

**Monthly performance after deployment.** Overall predicted vs actual stays close even after July. Calls precision *rises*, but only because many more patients no-show, not because the model got better:

![Monthly AUC slipping from 0.77 to 0.74 while predicted and actual rates stay within about a point](docs/images/monthly-performance.png)

**The alerts.** Input drift is loud; the real problem is telehealth miscalibration (predicted ~24% vs actual 31–35%):

![ALERTS view: INPUT_DRIFT, AUC_DROP and SEGMENT_MISCALIBRATION for telehealth every month from July to October](docs/images/alerts.png)

**Champion vs challenger, then promotion.** Rows are AUC, Brier, calls precision, calls recall and telehealth gap:

![V1 vs V2 on Sep–Oct 2026: V2 wins on every metric](docs/images/champion-challenger.png)

![V2 logged and promoted to the default version](docs/images/promotion.png)

## Run it

1. `cd generator && python generate_appointments.py` (needs numpy and pandas). Creates `data/appointments.csv`.
2. Optional dry run: `cd local && python validate_lifecycle.py` (adds scikit-learn and xgboost). Prints the numbers above (PSI differs; see below).
3. Snowflake: run `01_setup_and_load.sql` (upload the CSV, or a gzipped copy, to the `LANDING` stage when it says, or load it straight into the table with Snowsight's Load Data dialog and the `CSV_HEADER` file format), then `02_features.sql`. Expect 201,697 rows.
4. Import `snowflake/03_ml_lifecycle_notebook.ipynb` as a Snowflake Notebook in `CLINIC_ML.ML`. On the Python 3.12 container runtime the packages are already installed; on a warehouse runtime, add `snowflake-ml-python`, `xgboost`, `scikit-learn` and `pandas`. Run cells 1–6.
5. Run `04_monitoring.sql` to see the drift and alerts; then run cells 7–8.

Lessons from the real run, already fixed in the code: Snowpark returns small number columns as `int8` (widen them before arithmetic), Workspace notebooks start without a current database (set it in cell 1), and `ROWS` is a reserved word. The local dry run computes PSI with different bins, so it reports a larger PSI (~3.0) than Snowflake (~0.37); both are well past the 0.25 threshold.

## Design choices

- **Measure what the clinic does, not just AUC.** The metric that matters is "of the calls staff can make, how many reach a likely no-show."
- **Beat a baseline first.** A model that can't beat a one-line rule isn't worth maintaining.
- **Protected attributes stay out; fairness gets checked anyway.** Leaving payer out doesn't guarantee fair outcomes, so it's measured.
- **Monitor by segment.** Overall calibration can look fine while a whole group is under-served.
- **Decide the promotion rule before the comparison.** Otherwise it's easy to talk yourself into whichever model you prefer.
- **Humans stay in the loop.** The model only orders a call list; staff decide who to call and what to say.

---
Built by Brandy Murray · Snowflake Model Registry, Snowpark, XGBoost, SQL monitoring
