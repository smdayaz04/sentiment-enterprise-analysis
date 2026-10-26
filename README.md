# Pulse - Enterprise Reputation Intelligence

Pulse is a CSE4005 e-commerce reputation analysis project built with Sentiment140. It contains a full-data Streamlit dashboard and a separate small coursework pipeline for warehousing, OLAP, and machine learning.

## Dataset

The source file is `data/sentiment140.csv`. It contains 1,600,000 historical tweets from 2009. Sentiment140 provides the original binary label for every row:

- `0` = negative
- `4` = positive

The dashboard reads the full local file. For the assessed data-warehousing and machine-learning work, `coursework_pipeline.py` creates a deterministic balanced sample of exactly 200 rows and nine features. This separation keeps the dashboard comprehensive while matching the course dataset-size requirement.

## What the dashboard does

- Filters tweets by topic keywords, custom keywords and date
- Shows positive and negative proportions
- Displays daily volume, sentiment momentum, and positive/negative language signals
- Compares two user-defined topics
- Lets a user test new English text with VADER

Topic filters are transparent e-commerce keyword groups stored in `config.py`: Customer service, Delivery, Product quality, and Price and payment. They do not claim that Sentiment140 contains verified topic or brand columns. Language charts use a reproducible sample of at most 20,000 tweets per sentiment to keep the interface responsive. All headline counts and sentiment percentages use the complete filtered result.

The sentiment index maps original labels to `-1` for negative and `+1` for positive, then reports the mean. VADER is separate and is used only in the manual text analyzer.

## Run locally

```powershell
python -m pip install -r requirements.txt
python -m streamlit run dashboard/app.py
```

Run checks with:

```powershell
python -m unittest discover -s tests -p "test_*.py"
python tests/check_app.py
```

## Coursework pipeline

Install the additional notebook and ML dependencies, then generate all assessed outputs:

```powershell
python -m pip install -r requirements-ml.txt
python coursework_pipeline.py
python ml_models.py
jupyter nbconvert --to notebook --execute notebooks/preprocessing_and_ml.ipynb --inplace
```

The pipeline produces:

- `coursework/sentiment140_coursework_200.csv`: 200 rows and nine features
- `warehouse/csv/`: five Oracle-ready table extracts
- `warehouse/oracle_schema.sql`: Oracle 23c star-schema DDL
- `warehouse/sqlldr/`: one SQL*Loader control file per table
- `warehouse/olap_queries.sql`: roll-up, drill-down, slice, dice, pivot, and cube
- `outputs/ml_results.json`: Naive Bayes and Logistic Regression evaluation results
- `docs/project_notebook.md`: dated project progress record

Run the Oracle DDL, SQL*Loader controls, and OLAP queries on the assigned Oracle instance. Oracle execution logs and screenshots cannot be produced without that external database.

## Deployment

The Streamlit entry point is `dashboard/app.py`. Local changes do not change the deployed app until they are committed and pushed to the GitHub branch configured in Streamlit Community Cloud.

Sentiment140 is historical and contains only positive and negative source labels. The dashboard is an academic analysis tool, not live social-media monitoring or a production crisis prediction system.

Presentation slides, project reports, and their temporary build files are kept outside this repository. The repository contains the application, coursework data, notebook, tests, and warehouse scripts.
