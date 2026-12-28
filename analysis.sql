-- Aggregate diagnostics only. The model uses no sex, age or education fields.
WITH profile AS (
  SELECT CASE WHEN pay_0 >= 2 THEN '2+ months'
              WHEN pay_0 = 1 THEN 'One month'
              ELSE 'Nonpositive code' END AS delay_band,
         target, bill_amt1 / limit_bal AS utilization
  FROM clients
)
SELECT delay_band, count(*) AS clients, avg(target) AS default_rate,
       median(utilization) AS median_utilization
FROM profile GROUP BY 1 ORDER BY default_rate DESC;
