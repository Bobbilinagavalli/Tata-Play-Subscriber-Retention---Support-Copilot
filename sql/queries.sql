-- Q1: Revenue by plan, using successful recharges only.
SELECT
    p.plan_name,
    CAST(SUM(r.amount_inr) AS INTEGER) AS total_revenue_inr,
    ROUND(AVG(r.amount_inr), 2) AS average_recharge_inr,
    COUNT(DISTINCT r.subscriber_id) AS subscriber_count
FROM recharges AS r
INNER JOIN subscribers AS s
    ON s.subscriber_id = r.subscriber_id
INNER JOIN plans AS p
    ON p.plan_id = s.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY SUM(r.amount_inr) DESC;

-- Q2: Subscribers with no successful recharge.
SELECT
    s.subscriber_id,
    s.tenure_months
FROM subscribers AS s
LEFT JOIN (
    SELECT DISTINCT subscriber_id
    FROM recharges
    WHERE status = 'success'
) AS successful
    ON successful.subscriber_id = s.subscriber_id
WHERE successful.subscriber_id IS NULL
ORDER BY s.subscriber_id;

-- Q3: Successful recharge totals and three city-level rankings.
WITH subscriber_totals AS (
    SELECT
        s.subscriber_id,
        s.city,
        COALESCE(SUM(r.amount_inr), 0) AS total_amount_inr
    FROM subscribers AS s
    LEFT JOIN recharges AS r
        ON r.subscriber_id = s.subscriber_id
        AND r.status = 'success'
    GROUP BY s.subscriber_id, s.city
)
SELECT
    subscriber_id,
    city,
    total_amount_inr,
    RANK() OVER (
        PARTITION BY city
        ORDER BY total_amount_inr DESC
    ) AS rank,
    DENSE_RANK() OVER (
        PARTITION BY city
        ORDER BY total_amount_inr DESC
    ) AS dense_rank,
    ROW_NUMBER() OVER (
        PARTITION BY city
        ORDER BY total_amount_inr DESC, subscriber_id
    ) AS row_number
FROM subscriber_totals
ORDER BY city, row_number;

-- Q4: TP00010 successful recharges with a date-ordered running total.
SELECT
    recharge_id,
    recharge_date,
    amount_inr,
    SUM(amount_inr) OVER (
        ORDER BY recharge_date, recharge_id
    ) AS running_total_inr
FROM recharges
WHERE subscriber_id = 'TP00010'
    AND status = 'success'
ORDER BY recharge_date, recharge_id;
