"""Build the small coursework dataset and Oracle star-schema CSV files."""
from html import unescape
from pathlib import Path
import re

import pandas as pd

import config


ROOT = Path(__file__).resolve().parent
# Raw dataset location.
RAW_PATH = ROOT / 'data' / 'sentiment140.csv'
COURSEWORK_PATH = ROOT / 'coursework' / 'sentiment140_coursework_200.csv'
WAREHOUSE_DIR = ROOT / 'warehouse' / 'csv'
RAW_COLUMNS = ['target', 'id', 'date', 'flag', 'user', 'text']
FEATURE_COLUMNS = [
    'tweet_id', 'tweet_date', 'user_name', 'tweet_text', 'source_label',
    'topic', 'text_length', 'word_count', 'sentiment_score',
]


def clean_text(value):
    # Decode HTML entities.
    text = unescape(str(value))
    # Remove links and @mentions.
    text = re.sub(r'https?://\S+|www\.\S+|@\w+', '', text)
    # Remove extra spaces.
    return re.sub(r'\s+', ' ', text).strip()


def assign_topic(text):
    # Assign the first matching keyword topic.
    lowered = text.lower()
    for topic, keywords in config.BRAND_KEYWORDS.items():
        if any(re.search(rf'\b{re.escape(word.lower())}\b', lowered) for word in keywords):
            return topic
    return 'General'


def build_coursework_sample(raw_path=RAW_PATH, rows_per_label=100):
    """Return a deterministic 200-row, nine-feature balanced sample."""
    # Import the raw dataset.
    raw = pd.read_csv(raw_path, encoding='latin-1', names=RAW_COLUMNS,
                      dtype={'target':'int8', 'id':'int64', 'user':'string', 'text':'string'},
                      on_bad_lines='skip')
    # Keep valid sentiment labels and remove duplicate tweet IDs.
    raw = raw[raw['target'].isin([0, 4])].drop_duplicates('id').copy()
    # Clean tweet text and handle missing text.
    raw['tweet_text'] = raw['text'].fillna('').map(clean_text)
    # Remove empty tweets.
    raw = raw[raw['tweet_text'].ne('')].copy()
    # Select 100 tweets from each sentiment class.
    parts = [group.sample(rows_per_label, random_state=42)
             for _, group in raw.groupby('target', sort=True)]
    sample = pd.concat(parts).sample(frac=1, random_state=42).reset_index(drop=True)
    # Convert the source date into a calendar date.
    sample['tweet_date'] = pd.to_datetime(
        sample['date'].str.replace(r'\s(?:PDT|PST)\s', ' ', regex=True),
        format='%a %b %d %H:%M:%S %Y', errors='raise').dt.date
    # Add topic and text-length features.
    sample['topic'] = sample['tweet_text'].map(assign_topic)
    sample['text_length'] = sample['tweet_text'].str.len().astype('int16')
    sample['word_count'] = sample['tweet_text'].str.split().str.len().astype('int16')
    # Map labels to -1 and +1 for reporting, not model input.
    sample['sentiment_score'] = sample['target'].map({0: -1, 4: 1}).astype('int8')
    sample = sample.rename(columns={'id':'tweet_id', 'user':'user_name', 'target':'source_label'})
    return sample[FEATURE_COLUMNS]


def build_star_schema(sample):
    # Build the star schema: one tweet fact table and four dimensions.
    dates = pd.to_datetime(sample['tweet_date'])
    # Date dimension.
    dim_date = pd.DataFrame({'full_date': sorted(dates.dt.date.unique())})
    parsed = pd.to_datetime(dim_date['full_date'])
    dim_date.insert(0, 'date_key', parsed.dt.strftime('%Y%m%d').astype('int32'))
    dim_date['day_no'] = parsed.dt.day
    dim_date['month_no'] = parsed.dt.month
    dim_date['month_name'] = parsed.dt.month_name()
    dim_date['quarter_no'] = parsed.dt.quarter
    dim_date['year_no'] = parsed.dt.year

    # User dimension.
    users = sorted(sample['user_name'].astype(str).unique())
    dim_user = pd.DataFrame({'user_key': range(1, len(users)+1), 'user_name': users})
    # Topic dimension.
    topics = ['General', *config.BRAND_KEYWORDS.keys()]
    dim_topic = pd.DataFrame({
        'topic_key': range(1, len(topics)+1), 'topic_name': topics,
        'keywords': ['', *[', '.join(config.BRAND_KEYWORDS[name]) for name in config.BRAND_KEYWORDS]],
    })
    # Sentiment dimension.
    dim_polarity = pd.DataFrame({
        'polarity_key': [1, 2], 'source_label': [0, 4],
        'polarity_name': ['Negative', 'Positive'], 'score_value': [-1, 1],
    })

    # Fact table: one row per sampled tweet.
    fact = sample.copy()
    fact.insert(0, 'tweet_key', range(1, len(fact)+1))
    # Link fact rows to their dimension keys.
    fact['date_key'] = pd.to_datetime(fact.pop('tweet_date')).dt.strftime('%Y%m%d').astype('int32')
    fact['user_key'] = fact.pop('user_name').astype(str).map(dict(zip(dim_user.user_name, dim_user.user_key)))
    fact['topic_key'] = fact.pop('topic').map(dict(zip(dim_topic.topic_name, dim_topic.topic_key)))
    fact['polarity_key'] = fact.pop('source_label').map(dict(zip(dim_polarity.source_label, dim_polarity.polarity_key)))
    fact = fact[['tweet_key','tweet_id','date_key','user_key','topic_key','polarity_key',
                 'tweet_text','text_length','word_count','sentiment_score']]
    return {'dim_date':dim_date, 'dim_user':dim_user, 'dim_topic':dim_topic,
            'dim_polarity':dim_polarity, 'fact_tweet':fact}


def validate_schema(tables):
    # Check row counts and missing dimension references.
    fact = tables['fact_tweet']
    checks = {
        'fact_rows': len(fact),
        'balanced_labels': tables['dim_polarity']['source_label'].tolist() == [0, 4],
        'orphan_dates': int((~fact.date_key.isin(tables['dim_date'].date_key)).sum()),
        'orphan_users': int((~fact.user_key.isin(tables['dim_user'].user_key)).sum()),
        'orphan_topics': int((~fact.topic_key.isin(tables['dim_topic'].topic_key)).sum()),
        'orphan_polarities': int((~fact.polarity_key.isin(tables['dim_polarity'].polarity_key)).sum()),
    }
    if checks != {'fact_rows':200, 'balanced_labels':True, 'orphan_dates':0,
                  'orphan_users':0, 'orphan_topics':0, 'orphan_polarities':0}:
        raise ValueError(f'Warehouse validation failed: {checks}')
    return checks


def export_all():
    sample = build_coursework_sample()
    COURSEWORK_PATH.parent.mkdir(parents=True, exist_ok=True)
    WAREHOUSE_DIR.mkdir(parents=True, exist_ok=True)
    # Save the cleaned sample.
    sample.to_csv(COURSEWORK_PATH, index=False)
    # Create and validate the star-schema tables.
    tables = build_star_schema(sample)
    checks = validate_schema(tables)
    # Export each table as a CSV file.
    for name, table in tables.items():
        table.to_csv(WAREHOUSE_DIR / f'{name}.csv', index=False)
    return sample, tables, checks


if __name__ == '__main__':
    sample, tables, checks = export_all()
    print(f'Created {len(sample)} coursework rows with {len(sample.columns)} features')
    print(', '.join(f'{name}={len(table)}' for name, table in tables.items()))
    print(checks)
