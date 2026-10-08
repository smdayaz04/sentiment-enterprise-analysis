OPTIONS (SKIP=1)
LOAD DATA
INFILE '../csv/dim_date.csv'
REPLACE INTO TABLE dim_date
FIELDS TERMINATED BY ',' OPTIONALLY ENCLOSED BY '"'
TRAILING NULLCOLS
(date_key, full_date DATE "YYYY-MM-DD", day_no, month_no, month_name, quarter_no, year_no)
