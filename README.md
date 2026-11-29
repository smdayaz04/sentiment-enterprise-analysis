# Toneline

<img src="assets/toneline-logo.svg" alt="Toneline logo" width="72">

Toneline is an interactive sentiment dashboard for exploring historical Sentiment140 tweets. Filter by topic, keyword, or date, then inspect daily volume, sentiment shifts, and the tweets behind each result.

## Run Toneline

```powershell
python -m pip install -r requirements.txt
python -m streamlit run dashboard/app.py
```

The dashboard opens with a bundled 200-tweet preview. Choose **Full archive** to explore the original 1.6 million historical tweets. The first load downloads about 78 MiB from Stanford. The CSV and processed cache live in `data/`.

## Explore the dashboard

- **Overview** shows tweet counts, sentiment mix, daily volume, a seven-calendar-day sentiment trend, and frequent terms.
- **Tweet explorer** supports search, sentiment filters, and CSV export.
- **Compare topics** contrasts two keyword groups that can overlap.
- **Analyze text** scores new English text with VADER.
- **Models** runs a supervised benchmark and displays evaluation metrics and confusion matrices.

Archive metrics use the original positive and negative labels. The sentiment index is the mean after mapping positive to +1 and negative to −1. Topic groups use keyword rules in `config.py`. The preview is balanced by design, so use the full archive to examine sentiment distributions.

## Model benchmark

```powershell
python ml_models.py
```

Both Multinomial Naive Bayes and Logistic Regression use TF-IDF features and the same stratified 80/20 split. The bundled sample yields 160 training tweets and 40 held-out tweets. Treat the results as a reproducible baseline on a small sample. The CLI saves metrics to `outputs/ml_results.json`. The preprocessing and evaluation notebook is in `notebooks/`. Install `requirements-ml.txt` to run it in Jupyter.

## Warehouse

`warehouse_pipeline.py` rebuilds the balanced sample and Oracle star-schema extracts from the raw archive. Open **Full archive** in the dashboard first to fetch the source CSV, then run `python warehouse_pipeline.py`. The `warehouse/` directory contains the Oracle schema, SQL*Loader controls, CSV extracts, and OLAP queries.

## Checks

```powershell
python -m unittest discover -s tests -p "test_*.py"
python tests/check_app.py
```
