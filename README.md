# Pulse - Enterprise Reputation Intelligence

Pulse is a Streamlit dashboard built on the local Sentiment140 dataset.

## Dataset

The source file is `data/sentiment140.csv`. It contains 1,600,000 historical tweets from 2009. Sentiment140 provides the original binary label for every row:

- `0` = negative
- `4` = positive

The dashboard reads the full local file. It does not use synthetic data, an uploaded replacement, or a separate 200-row course dataset.

## What the dashboard does

- Filters tweets by topic keywords, custom keywords and date
- Shows positive and negative proportions
- Displays daily sentiment trends and frequent negative terms
- Compares two user-defined topics
- Lets a user test new English text with VADER

Topic filters are transparent keyword groups stored in `config.py`. They do not claim that Sentiment140 contains verified sector or brand columns. Topic-word charts use a reproducible sample of at most 20,000 negative tweets, and the length chart uses at most 50,000 filtered tweets, to keep the interface responsive. All headline counts and sentiment percentages use the complete filtered result.

The sentiment index maps original labels to `-1` for negative and `+1` for positive, then reports the mean. VADER is separate and is used only in the manual text analyzer.

## Run locally

```powershell
python -m pip install -r requirements.txt
python -m streamlit run dashboard/app.py
```

Run checks with:

```powershell
python -m unittest discover -s tests -p "test_analytics.py"
python tests/check_app.py
```

## Deployment

The Streamlit entry point is `dashboard/app.py`. Local changes do not change the deployed app until they are committed and pushed to the GitHub branch configured in Streamlit Community Cloud.

Sentiment140 is historical and contains only positive and negative source labels. The dashboard is an academic analysis tool, not live social-media monitoring or a production crisis prediction system.
