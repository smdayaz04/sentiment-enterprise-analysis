OPTIONS (SKIP=1)
LOAD DATA
INFILE '../csv/dim_polarity.csv'
REPLACE INTO TABLE dim_polarity
FIELDS TERMINATED BY ',' OPTIONALLY ENCLOSED BY '"'
TRAILING NULLCOLS
(polarity_key, source_label, polarity_name CHAR, score_value)
