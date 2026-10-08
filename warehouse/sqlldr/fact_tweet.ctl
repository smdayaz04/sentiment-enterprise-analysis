OPTIONS (SKIP=1)
LOAD DATA
INFILE '../csv/fact_tweet.csv'
REPLACE INTO TABLE fact_tweet
FIELDS TERMINATED BY ',' OPTIONALLY ENCLOSED BY '"'
TRAILING NULLCOLS
(tweet_key, tweet_id, date_key, user_key, topic_key, polarity_key,
 tweet_text CHAR(500), text_length, word_count, sentiment_score)
