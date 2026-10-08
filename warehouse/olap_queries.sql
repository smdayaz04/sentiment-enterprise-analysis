-- 1. ROLL-UP: month, year, and grand totals.
SELECT d.year_no, d.month_name, COUNT(*) AS tweets,
       ROUND(AVG(f.sentiment_score), 3) AS sentiment_index
FROM fact_tweet f JOIN dim_date d ON f.date_key = d.date_key
GROUP BY ROLLUP(d.year_no, d.month_name)
ORDER BY d.year_no, d.month_name;

-- 2. DRILL-DOWN: June 2009 by day.
SELECT d.full_date, COUNT(*) AS tweets,
       ROUND(AVG(f.sentiment_score), 3) AS sentiment_index
FROM fact_tweet f JOIN dim_date d ON f.date_key = d.date_key
WHERE d.year_no = 2009 AND d.month_no = 6
GROUP BY d.full_date
ORDER BY d.full_date;

-- 3. SLICE: Delivery topic only.
SELECT p.polarity_name, COUNT(*) AS tweets
FROM fact_tweet f
JOIN dim_topic t ON f.topic_key = t.topic_key
JOIN dim_polarity p ON f.polarity_key = p.polarity_key
WHERE t.topic_name = 'Delivery'
GROUP BY p.polarity_name;

-- 4. DICE: two e-commerce topics across May and June.
SELECT t.topic_name, d.month_name, COUNT(*) AS tweets,
       ROUND(AVG(f.sentiment_score), 3) AS sentiment_index
FROM fact_tweet f
JOIN dim_topic t ON f.topic_key = t.topic_key
JOIN dim_date d ON f.date_key = d.date_key
WHERE t.topic_name IN ('Customer service', 'Delivery')
  AND d.month_no IN (5, 6)
GROUP BY t.topic_name, d.month_name
ORDER BY t.topic_name, d.month_name;

-- 5. PIVOT: positive and negative counts per month.
SELECT * FROM (
  SELECT d.month_name, p.polarity_name, f.tweet_key
  FROM fact_tweet f
  JOIN dim_date d ON f.date_key = d.date_key
  JOIN dim_polarity p ON f.polarity_key = p.polarity_key
)
PIVOT (COUNT(tweet_key) FOR polarity_name IN
       ('Positive' AS positive, 'Negative' AS negative));

-- 6. CUBE: every topic and polarity subtotal.
SELECT t.topic_name, p.polarity_name, COUNT(*) AS tweets
FROM fact_tweet f
JOIN dim_topic t ON f.topic_key = t.topic_key
JOIN dim_polarity p ON f.polarity_key = p.polarity_key
GROUP BY CUBE(t.topic_name, p.polarity_name)
ORDER BY t.topic_name, p.polarity_name;

-- Validation evidence.
SELECT COUNT(*) AS fact_rows FROM fact_tweet;
SELECT COUNT(*) AS orphan_dates
FROM fact_tweet f LEFT JOIN dim_date d ON f.date_key = d.date_key
WHERE d.date_key IS NULL;
