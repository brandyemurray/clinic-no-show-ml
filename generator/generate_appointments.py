"""
Synthetic appointment data for a fictional ambulatory clinic network,
"Cedar Valley Medical Group" (12 clinics), Jan 2025 - Oct 2026.

Each row is one scheduled appointment and whether the patient showed up.
Everything is synthetic: no real patients, clinics or outcomes.

Built-in story for the ML lifecycle demo:
  * Jan 2025 - Jun 2026: stable behavior. Text reminders reach ~85% of
    patients; typical lead time ~14 days.
  * From Jul 1, 2026 ("the scheduling change"): the network switches
    reminder vendors and a provider shortage pushes appointments further out.
      - reminder coverage drops to ~55%
      - lead times grow by ~10 days on average
      - telehealth no-shows rise (a concept shift the model can't see)
    A model trained on 2025 data should drift and lose accuracy here.

Columns:
  appointment_id, appointment_date, clinic_id, patient_id, specialty,
  visit_type, appt_hour, day_of_week, lead_time_days, reminder_sent,
  new_patient, prior_appointments, prior_no_shows, distance_miles,
  age_band, payer, no_show

Notes:
  * prior_appointments / prior_no_shows only count appointments BEFORE the
    current one (no target leakage).
  * payer is included for fairness checks and is NOT a model feature.

Usage: python generate_appointments.py --out ../data/appointments.csv --seed 11
"""

import argparse
import os

import numpy as np
import pandas as pd

SPECIALTIES = ["primary_care", "cardiology", "orthopedics", "behavioral_health", "pediatrics"]
SPEC_P = [0.42, 0.14, 0.16, 0.14, 0.14]
VISIT_TYPES = ["follow_up", "new_visit", "telehealth", "procedure"]
AGE_BANDS = ["0-17", "18-34", "35-49", "50-64", "65+"]
PAYERS = ["commercial", "medicare", "medicaid", "self_pay"]
DRIFT_DATE = pd.Timestamp("2026-07-01")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "data", "appointments.csv"))
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--patients", type=int, default=40000)
    ap.add_argument("--per_clinic_day", type=int, default=36)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    # --- patient pool (persistent traits) ------------------------------------
    n = args.patients
    age = rng.choice(len(AGE_BANDS), n, p=[0.16, 0.22, 0.22, 0.20, 0.20])
    payer = np.where(age == 4, rng.choice(4, n, p=[0.15, 0.75, 0.07, 0.03]),
                     rng.choice(4, n, p=[0.60, 0.02, 0.30, 0.08]))
    home_clinic = rng.integers(0, 12, n)
    # Medicaid and self-pay patients live a little further out on average.
    distance = np.round(rng.gamma(2.0, 4.0, n) * np.where(np.isin(payer, [2, 3]), 1.35, 1.0), 1)
    reliability = rng.normal(0, 0.55, n)             # hidden personal tendency
    prior_appts = np.zeros(n, dtype=np.int32)
    prior_ns = np.zeros(n, dtype=np.int32)

    days = pd.bdate_range("2025-01-06", "2026-10-30")
    rows = []
    appt_id = 0
    for day in days:
        drifted = day >= DRIFT_DATE
        for clinic in range(12):
            k = max(5, int(rng.normal(args.per_clinic_day, 4)))
            # mostly the clinic's own patients
            local = np.flatnonzero(home_clinic == clinic)
            pid = np.where(rng.random(k) < 0.85,
                           rng.choice(local, k), rng.integers(0, n, k))
            pid = np.unique(pid)
            k = len(pid)

            spec = rng.choice(len(SPECIALTIES), k, p=SPEC_P)
            spec = np.where(age[pid] == 0, 4, np.where(spec == 4, 0, spec))  # pediatrics only for kids
            new_pt = prior_appts[pid] == 0
            vtype = np.where(new_pt, 1, rng.choice([0, 2, 3], k, p=[0.68, 0.22, 0.10]))
            hour = rng.choice(np.arange(8, 17), k)
            lead = np.clip(rng.gamma(1.6, 9.0, k) + (10 if drifted else 0), 0, 120).round().astype(int)
            reminder = rng.random(k) < (0.55 if drifted else 0.85)
            dow = day.dayofweek

            # --- true no-show probability ------------------------------------
            prior_rate = np.where(prior_appts[pid] > 0, prior_ns[pid] / np.maximum(prior_appts[pid], 1), 0.12)
            z = (-2.35
                 + 0.028 * np.minimum(lead, 60)
                 + 2.4 * prior_rate
                 - 0.75 * reminder
                 + 0.35 * new_pt
                 + np.select([vtype == 2, vtype == 3], [-0.35 + (0.65 if drifted else 0), -0.7], 0)
                 + np.select([spec == 3, spec == 1], [0.35, -0.15], 0)
                 + (0.15 if dow == 0 else 0) + (0.22 if dow == 4 else 0)
                 + 0.20 * (hour == 8)
                 + 0.018 * distance[pid]
                 + np.select([age[pid] == 1, age[pid] == 4], [0.35, -0.25], 0)
                 + np.select([payer[pid] == 2, payer[pid] == 3], [0.30, 0.40], 0)
                 + reliability[pid])
            p = 1 / (1 + np.exp(-z))
            y = rng.random(k) < p

            for i in range(k):
                rows.append((appt_id, day.date(), f"CVMG-{clinic + 1:02d}", int(pid[i]),
                             SPECIALTIES[spec[i]], VISIT_TYPES[vtype[i]], int(hour[i]), int(dow),
                             int(lead[i]), bool(reminder[i]), bool(new_pt[i]),
                             int(prior_appts[pid[i]]), int(prior_ns[pid[i]]),
                             float(distance[pid[i]]), AGE_BANDS[age[pid[i]]], PAYERS[payer[pid[i]]],
                             int(y[i])))
                appt_id += 1
            prior_appts[pid] += 1
            prior_ns[pid] += y.astype(np.int32)

    cols = ["appointment_id", "appointment_date", "clinic_id", "patient_id", "specialty", "visit_type",
            "appt_hour", "day_of_week", "lead_time_days", "reminder_sent", "new_patient",
            "prior_appointments", "prior_no_shows", "distance_miles", "age_band", "payer", "no_show"]
    df = pd.DataFrame(rows, columns=cols)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"{len(df):,} appointments, {df.patient_id.nunique():,} patients")
    m = df.assign(month=pd.to_datetime(df.appointment_date).dt.to_period("M")).groupby("month").no_show.mean()
    print("no-show rate by quarter:", m.groupby(m.index.asfreq("Q")).mean().round(3).to_dict())


if __name__ == "__main__":
    main()
