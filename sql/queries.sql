-- sql/queries.sql -- Part A analytical queries against data/tataplay.db
-- Each query starts with a "-- name: <id>" line; src/part_a_data_foundation.py splits the file on those lines and runs each one.
-- Only successful recharges (status = 'success') are used unless a query says otherwise.

-- name: Q1_revenue_by_plan
-- Revenue, average recharge and distinct paying subscribers per plan (INNER JOIN recharges -> subscribers -> plans).
SELECT
    p.plan_name,
    SUM(r.amount_inr)                 AS total_revenue_inr,
    ROUND(AVG(r.amount_inr), 2)       AS avg_recharge_inr,
    COUNT(DISTINCT r.subscriber_id)   AS distinct_subscribers
FROM recharges AS r
INNER JOIN subscribers AS s ON s.subscriber_id = r.subscriber_id
INNER JOIN plans       AS p ON p.plan_id       = s.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY total_revenue_inr DESC;

-- name: Q2_never_recharged
-- Subscribers with no successful recharge at all. The status filter sits in the ON clause, not in WHERE,
-- so that subscribers whose only recharges failed or are pending still come through the LEFT JOIN with NULLs.
SELECT
    s.subscriber_id,
    s.city,
    s.plan_id,
    s.tenure_months,
    s.churned
FROM subscribers AS s
LEFT JOIN recharges AS r
       ON r.subscriber_id = s.subscriber_id
      AND r.status = 'success'
WHERE r.recharge_id IS NULL
ORDER BY s.subscriber_id;

-- name: Q3_city_ranking
-- Total successful recharge per subscriber, then RANK / DENSE_RANK / ROW_NUMBER side by side within each city.
WITH totals AS (
    SELECT s.subscriber_id, s.city, SUM(r.amount_inr) AS total_inr
    FROM subscribers AS s
    INNER JOIN recharges AS r ON r.subscriber_id = s.subscriber_id
    WHERE r.status = 'success'
    GROUP BY s.subscriber_id, s.city
)
SELECT
    city,
    subscriber_id,
    total_inr,
    RANK()       OVER (PARTITION BY city ORDER BY total_inr DESC)                 AS rank_,
    DENSE_RANK() OVER (PARTITION BY city ORDER BY total_inr DESC)                 AS dense_rank_,
    ROW_NUMBER() OVER (PARTITION BY city ORDER BY total_inr DESC, subscriber_id)  AS row_number_
FROM totals
ORDER BY city, row_number_;

-- name: Q4_running_total_TP00010
-- Running total of successful recharges for one subscriber, in date order (recharge_id breaks same-day ties).
SELECT
    recharge_id,
    recharge_date,
    amount_inr,
    SUM(amount_inr) OVER (ORDER BY recharge_date, recharge_id) AS running_total_inr
FROM recharges
WHERE subscriber_id = 'TP00010'
  AND status = 'success'
ORDER BY recharge_date, recharge_id;
