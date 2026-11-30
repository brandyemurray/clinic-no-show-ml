# Model card: NO_SHOW_MODEL (Cedar Valley Medical Group, fictional)

**Current default version:** V2 (promoted from V1 on the Sep–Oct 2026 comparison)

## Purpose
Rank tomorrow's appointments by the chance the patient won't show, so each clinic's front desk can make its ~6 reminder calls per day where they're most likely to help.

**Intended use:** ordering a reminder call list.
**Not for:** denying, delaying or overbooking care for any individual; any billing or eligibility decision; any use outside the clinics it was trained on.

## Data
- 201,697 synthetic appointments, 12 clinics, Jan 2025 – Oct 2026.
- Features: lead time, hour, weekday, prior appointments and no-shows (from earlier visits only), distance, reminder sent, new patient, specialty, visit type, age band.
- **Excluded on purpose:** payer. Kept only to check fairness.

## Performance
| Version | Trained on | Evaluated on | AUC | Calls precision (6/clinic/day) |
|---|---|---|---|---|
| Baseline rule | n/a | Q1 2026 | 0.725 | 42.8% |
| V1 | 2025 | Q1 2026 | 0.769 | 49.6% |
| V1 | 2025 | Sep–Oct 2026 | 0.739 | 60.4% |
| V2 | Jan 2025 – Aug 2026 | Sep–Oct 2026 | 0.752 | 62.0% |

(Call precision rises after July because no-shows themselves rose.)

## Fairness (V1, Q1 2026 holdout)
| Payer | Actual no-show rate | Mean predicted | AUC |
|---|---|---|---|
| Commercial | 17.7% | 18.7% | 0.761 |
| Medicaid | 23.9% | 22.3% | 0.776 |
| Medicare | 12.4% | 13.6% | 0.740 |
| Self-pay | 25.5% | 22.7% | 0.760 |

Ranking quality is similar across groups. The model slightly under-predicts for Medicaid and self-pay patients, which could lower their place on call lists. Watch this monthly.

## Known limitations
- **Telehealth after July 2026:** V2 still under-predicts telehealth no-shows by ~6 points (V1: ~8). The cause isn't in the data; ask clinic staff what changed (link delivery, device issues, reminder timing).
- Behavior changes from scheduling policy are visible only after outcomes arrive (about one day later); a policy change should trigger an immediate review, not wait for the monthly check.
- Synthetic data: real-world drivers (transportation, weather, work schedules) are simplified.

## Monitoring
- Monthly: AUC, overall calibration, **calibration by visit type**, lead-time PSI, reminder coverage (`CLINIC_ML.MONITOR.MODEL_HEALTH`, `ALERTS`).
- Alert thresholds: segment calibration gap > 5 points (n ≥ 500), AUC < 0.75, PSI > 0.25 (PSI alone is a reason to look, not to retrain).

## Promotion rule
A new version becomes default only if it beats the current one on AUC **and** reduces the largest segment calibration gap, on the most recent two months, with the rule agreed before the comparison runs.

## Owner and review
Model owner: Data & AI architecture. Clinical operations lead reviews quarterly and after any scheduling or reminder-process change.
