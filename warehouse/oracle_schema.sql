-- Oracle 23c star schema. Load dimensions before the fact table.
-- Reset existing warehouse tables.
BEGIN EXECUTE IMMEDIATE 'DROP TABLE fact_tweet CASCADE CONSTRAINTS'; EXCEPTION WHEN OTHERS THEN NULL; END;
/
BEGIN EXECUTE IMMEDIATE 'DROP TABLE dim_date CASCADE CONSTRAINTS'; EXCEPTION WHEN OTHERS THEN NULL; END;
/
BEGIN EXECUTE IMMEDIATE 'DROP TABLE dim_user CASCADE CONSTRAINTS'; EXCEPTION WHEN OTHERS THEN NULL; END;
/
BEGIN EXECUTE IMMEDIATE 'DROP TABLE dim_topic CASCADE CONSTRAINTS'; EXCEPTION WHEN OTHERS THEN NULL; END;
/
BEGIN EXECUTE IMMEDIATE 'DROP TABLE dim_polarity CASCADE CONSTRAINTS'; EXCEPTION WHEN OTHERS THEN NULL; END;
/

-- Date dimension.
CREATE TABLE dim_date (
  date_key NUMBER(8) PRIMARY KEY,
  full_date DATE NOT NULL,
  day_no NUMBER(2) NOT NULL,
  month_no NUMBER(2) NOT NULL,
  month_name VARCHAR2(12) NOT NULL,
  quarter_no NUMBER(1) NOT NULL,
  year_no NUMBER(4) NOT NULL
);

-- User dimension.
CREATE TABLE dim_user (
  user_key NUMBER PRIMARY KEY,
  user_name VARCHAR2(100) NOT NULL UNIQUE
);

-- Topic dimension.
CREATE TABLE dim_topic (
  topic_key NUMBER(3) PRIMARY KEY,
  topic_name VARCHAR2(40) NOT NULL UNIQUE,
  keywords VARCHAR2(400)
);

-- Sentiment dimension.
CREATE TABLE dim_polarity (
  polarity_key NUMBER(1) PRIMARY KEY,
  source_label NUMBER(1) NOT NULL UNIQUE,
  polarity_name VARCHAR2(10) NOT NULL,
  score_value NUMBER(2) NOT NULL
);

-- Fact table: one row per tweet.
CREATE TABLE fact_tweet (
  tweet_key NUMBER PRIMARY KEY,
  tweet_id NUMBER(20) NOT NULL UNIQUE,
  -- Foreign keys connecting the fact table to its dimensions.
  date_key NUMBER(8) NOT NULL REFERENCES dim_date(date_key),
  user_key NUMBER NOT NULL REFERENCES dim_user(user_key),
  topic_key NUMBER(3) NOT NULL REFERENCES dim_topic(topic_key),
  polarity_key NUMBER(1) NOT NULL REFERENCES dim_polarity(polarity_key),
  tweet_text VARCHAR2(500) NOT NULL,
  text_length NUMBER(4) NOT NULL,
  word_count NUMBER(3) NOT NULL,
  sentiment_score NUMBER(2) NOT NULL
);

CREATE INDEX ix_fact_date ON fact_tweet(date_key);
CREATE INDEX ix_fact_topic ON fact_tweet(topic_key);
CREATE INDEX ix_fact_polarity ON fact_tweet(polarity_key);
COMMIT;
