-- 02_features.sql
-- One feature view used for training, scoring and monitoring, so all three
-- see exactly the same definitions.

USE WAREHOUSE ML_WH;
USE SCHEMA CLINIC_ML.FEATURES;

CREATE OR REPLACE VIEW APPOINTMENT_FEATURES
  COMMENT = 'Model-ready features. Prior counts use only earlier appointments (no leakage). PAYER is carried for fairness checks only.'
AS
SELECT
  APPOINTMENT_ID,
  APPOINTMENT_DATE,
  TO_CHAR(APPOINTMENT_DATE, 'YYYY-MM')                       AS MONTH,
  CLINIC_ID,
  SPECIALTY,
  VISIT_TYPE,
  AGE_BAND,
  APPT_HOUR,
  DAY_OF_WEEK,
  LEAD_TIME_DAYS,
  IFF(REMINDER_SENT, 1, 0)                                   AS REMINDER_SENT,
  IFF(NEW_PATIENT, 1, 0)                                     AS NEW_PATIENT,
  PRIOR_APPOINTMENTS,
  PRIOR_NO_SHOWS,
  IFF(PRIOR_APPOINTMENTS > 0, PRIOR_NO_SHOWS / PRIOR_APPOINTMENTS, -1) AS PRIOR_NO_SHOW_RATE,
  DISTANCE_MILES,
  PAYER,
  NO_SHOW,
  CASE
    WHEN APPOINTMENT_DATE <  '2026-01-01' THEN 'TRAIN_V1'
    WHEN APPOINTMENT_DATE <  '2026-04-01' THEN 'HOLDOUT'
    ELSE 'SERVE'
  END                                                        AS SPLIT
FROM CLINIC_ML.RAW.APPOINTMENTS;

SELECT SPLIT, COUNT(*) AS ROW_COUNT, ROUND(AVG(NO_SHOW), 3) AS NO_SHOW_RATE
FROM APPOINTMENT_FEATURES GROUP BY 1 ORDER BY 1;
