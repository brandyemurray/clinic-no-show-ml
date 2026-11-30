-- 04_monitoring.sql
-- Drift and calibration monitoring on CLINIC_ML.ML.SCORES (written by the notebook).
-- The lesson this demo is built around: the loudest drift alarm (input drift)
-- isn't always the one that matters. Check calibration by segment too.

USE WAREHOUSE ML_WH;
USE SCHEMA CLINIC_ML.MONITOR;

-- 1. Input drift: Population Stability Index for lead time, against training deciles.
--    Rule of thumb: < 0.10 stable · 0.10-0.25 watch · > 0.25 major shift.
CREATE OR REPLACE VIEW PSI_LEAD_TIME AS
WITH edges AS (
  SELECT
    PERCENTILE_CONT(0.1) WITHIN GROUP (ORDER BY LEAD_TIME_DAYS) AS P1,
    PERCENTILE_CONT(0.2) WITHIN GROUP (ORDER BY LEAD_TIME_DAYS) AS P2,
    PERCENTILE_CONT(0.3) WITHIN GROUP (ORDER BY LEAD_TIME_DAYS) AS P3,
    PERCENTILE_CONT(0.4) WITHIN GROUP (ORDER BY LEAD_TIME_DAYS) AS P4,
    PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY LEAD_TIME_DAYS) AS P5,
    PERCENTILE_CONT(0.6) WITHIN GROUP (ORDER BY LEAD_TIME_DAYS) AS P6,
    PERCENTILE_CONT(0.7) WITHIN GROUP (ORDER BY LEAD_TIME_DAYS) AS P7,
    PERCENTILE_CONT(0.8) WITHIN GROUP (ORDER BY LEAD_TIME_DAYS) AS P8,
    PERCENTILE_CONT(0.9) WITHIN GROUP (ORDER BY LEAD_TIME_DAYS) AS P9
  FROM CLINIC_ML.FEATURES.APPOINTMENT_FEATURES WHERE SPLIT = 'TRAIN_V1'
),
binned AS (
  SELECT f.SPLIT, f.MONTH,
    CASE WHEN f.LEAD_TIME_DAYS <= e.P1 THEN 1 WHEN f.LEAD_TIME_DAYS <= e.P2 THEN 2
         WHEN f.LEAD_TIME_DAYS <= e.P3 THEN 3 WHEN f.LEAD_TIME_DAYS <= e.P4 THEN 4
         WHEN f.LEAD_TIME_DAYS <= e.P5 THEN 5 WHEN f.LEAD_TIME_DAYS <= e.P6 THEN 6
         WHEN f.LEAD_TIME_DAYS <= e.P7 THEN 7 WHEN f.LEAD_TIME_DAYS <= e.P8 THEN 8
         WHEN f.LEAD_TIME_DAYS <= e.P9 THEN 9 ELSE 10 END AS BIN
  FROM CLINIC_ML.FEATURES.APPOINTMENT_FEATURES f CROSS JOIN edges e
),
expected AS (
  SELECT BIN, COUNT(*) / SUM(COUNT(*)) OVER () AS E
  FROM binned WHERE SPLIT = 'TRAIN_V1' GROUP BY BIN
),
actual AS (
  SELECT MONTH, BIN, COUNT(*) / SUM(COUNT(*)) OVER (PARTITION BY MONTH) AS A
  FROM binned WHERE SPLIT = 'SERVE' GROUP BY MONTH, BIN
)
SELECT a.MONTH,
       ROUND(SUM((GREATEST(a.A, 0.0001) - GREATEST(x.E, 0.0001))
                 * LN(GREATEST(a.A, 0.0001) / GREATEST(x.E, 0.0001))), 3) AS PSI_LEAD_TIME
FROM actual a JOIN expected x USING (BIN)
GROUP BY a.MONTH;

-- 2. Reminder coverage drift (a binary feature: just compare rates).
CREATE OR REPLACE VIEW REMINDER_COVERAGE AS
SELECT MONTH, ROUND(AVG(REMINDER_SENT), 3) AS REMINDER_RATE,
       (SELECT ROUND(AVG(REMINDER_SENT), 3) FROM CLINIC_ML.FEATURES.APPOINTMENT_FEATURES WHERE SPLIT = 'TRAIN_V1') AS TRAINING_RATE
FROM CLINIC_ML.FEATURES.APPOINTMENT_FEATURES
WHERE SPLIT = 'SERVE'
GROUP BY MONTH;

-- 3. Calibration by segment: is the model still right for each kind of visit?
CREATE OR REPLACE VIEW SEGMENT_CALIBRATION AS
SELECT MODEL_VERSION, MONTH, VISIT_TYPE,
       COUNT(*)                           AS N,
       ROUND(AVG(NO_SHOW), 3)             AS ACTUAL_RATE,
       ROUND(AVG(SCORE), 3)               AS PREDICTED_RATE,
       ROUND(AVG(SCORE) - AVG(NO_SHOW), 3) AS GAP          -- negative = model under-predicts no-shows
FROM CLINIC_ML.ML.SCORES
GROUP BY 1, 2, 3;

-- 4. One monthly health view: drift, overall calibration, AUC.
CREATE OR REPLACE VIEW MODEL_HEALTH AS
SELECT p.MONTH, p.MODEL_VERSION, p.N,
       ROUND(p.ACTUAL_RATE, 3)    AS ACTUAL_RATE,
       ROUND(p.PREDICTED_RATE, 3) AS PREDICTED_RATE,
       ROUND(p.AUC, 3)            AS AUC,
       d.PSI_LEAD_TIME,
       r.REMINDER_RATE, r.TRAINING_RATE AS REMINDER_RATE_IN_TRAINING
FROM MONTHLY_PERFORMANCE p
LEFT JOIN PSI_LEAD_TIME d     ON d.MONTH = p.MONTH
LEFT JOIN REMINDER_COVERAGE r ON r.MONTH = p.MONTH;

SELECT * FROM MODEL_HEALTH ORDER BY MONTH;

-- 5. Alerts: what should page a human.
CREATE OR REPLACE VIEW ALERTS AS
SELECT MONTH, 'INPUT_DRIFT' AS ALERT,
       'Lead time PSI ' || PSI_LEAD_TIME || ' (> 0.25). Check whether the model still calibrates; drift alone is not a retrain trigger.' AS DETAIL
FROM PSI_LEAD_TIME WHERE PSI_LEAD_TIME > 0.25
UNION ALL
SELECT MONTH, 'SEGMENT_MISCALIBRATION',
       VISIT_TYPE || ': predicted ' || PREDICTED_RATE || ' vs actual ' || ACTUAL_RATE || ' (n=' || N || '). Patients in this segment are under-prioritized for calls.'
FROM SEGMENT_CALIBRATION
WHERE MODEL_VERSION = 'V1' AND N >= 500 AND ABS(GAP) > 0.05
UNION ALL
SELECT MONTH, 'AUC_DROP',
       'AUC ' || ROUND(AUC, 3) || ' vs holdout ~0.77.'
FROM MONTHLY_PERFORMANCE WHERE AUC < 0.75;

SELECT * FROM ALERTS ORDER BY MONTH, ALERT;

-- Expected (seed 11): INPUT_DRIFT from 2026-07 (PSI ~0.36-0.38); SEGMENT_MISCALIBRATION for
-- telehealth from 2026-07 (predicted ~0.24-0.25 vs actual ~0.31-0.35); AUC_DROP from about 2026-07/08.
-- Overall predicted vs actual stays close (~0.27 vs ~0.28), which is why the
-- overall number alone would have hidden the telehealth problem.

-- Production version: a scheduled Snowflake ALERT on this view, e.g.
-- CREATE OR REPLACE ALERT NO_SHOW_MODEL_HEALTH
--   WAREHOUSE = ML_WH SCHEDULE = 'USING CRON 0 7 * * MON America/Denver'
--   IF (EXISTS (SELECT 1 FROM CLINIC_ML.MONITOR.ALERTS
--               WHERE MONTH = TO_CHAR(DATEADD('month', -1, CURRENT_DATE()), 'YYYY-MM')))
--   THEN CALL SYSTEM$SEND_EMAIL('ML_EMAIL_INTEGRATION', 'ml-owner@example.com',
--        'No-show model needs review', 'See CLINIC_ML.MONITOR.ALERTS');
