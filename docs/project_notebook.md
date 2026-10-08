# CSE4005 Project Notebook

## Project

Pulse Enterprise Reputation Intelligence  
Student: Ayaz  
Registration number: 23BCE8499  
Domain: e-Commerce

## Progress log

| Date | Work completed | Evidence |
|---|---|---|
| 12-09-2026 | Project concept and Sentiment140 source selected | Repository and project proposal |
| 20-09-2026 | Full dataset loader, sentiment metrics, filters, and initial dashboard completed | Streamlit dashboard and source modules |
| 02-10-2026 | Dashboard simplified to one data source and redesigned | Deployed application and automated app check |
| 09-10-2026 | Created balanced 200-row, nine-feature coursework dataset | `coursework/sentiment140_coursework_200.csv` |
| 09-10-2026 | Implemented five-table Oracle star schema and SQL*Loader controls | `warehouse/` scripts and five CSV extracts |
| 09-10-2026 | Added roll-up, drill-down, slice, dice, pivot, and cube queries | `warehouse/olap_queries.sql` |
| 09-10-2026 | Implemented Naive Bayes and Logistic Regression with TF-IDF | `ml_models.py` and executed notebook |
| 09-10-2026 | Ran pipeline, unit, and Streamlit checks | Test results recorded in Review 2 document |

## Pending practical evidence

Run `warehouse/oracle_schema.sql` and the five SQL*Loader controls in the assigned Oracle 23c environment. Then run `warehouse/olap_queries.sql` and add screenshots of table counts, zero rejected rows, integrity validation, and the six OLAP outputs to the record book.
