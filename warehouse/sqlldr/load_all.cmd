@echo off
set /p ORACLE_LOGIN=Enter Oracle login (user/password@service): 
sqlldr userid=%ORACLE_LOGIN% control=dim_date.ctl log=dim_date.log bad=dim_date.bad
sqlldr userid=%ORACLE_LOGIN% control=dim_user.ctl log=dim_user.log bad=dim_user.bad
sqlldr userid=%ORACLE_LOGIN% control=dim_topic.ctl log=dim_topic.log bad=dim_topic.bad
sqlldr userid=%ORACLE_LOGIN% control=dim_polarity.ctl log=dim_polarity.log bad=dim_polarity.bad
sqlldr userid=%ORACLE_LOGIN% control=fact_tweet.ctl log=fact_tweet.log bad=fact_tweet.bad
echo Load complete. Review the five log files before running olap_queries.sql.
