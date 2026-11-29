from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd


DATA_PATH = Path(__file__).resolve().parent / 'data' / 'sentiment140.csv'
# Cached dataframe for faster loading.
CACHE_PATH = DATA_PATH.with_name('sentiment140_dashboard.pkl')
DATASET_ROWS = 1_600_000
DATASET_URL = 'https://cs.stanford.edu/people/alecmgo/trainingandtestdata.zip'
ARCHIVE_MEMBER = 'training.1600000.processed.noemoticon.csv'


def _ensure_dataset():
    """Download the official Sentiment140 archive when the CSV is not bundled."""
    if DATA_PATH.exists():
        return
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=DATA_PATH.parent) as staging:
        archive = Path(staging) / 'sentiment140.zip'
        extracted = Path(staging) / DATA_PATH.name
        with urlopen(DATASET_URL, timeout=120) as response, archive.open('wb') as target:
            shutil.copyfileobj(response, target)
        with ZipFile(archive) as zipped, zipped.open(ARCHIVE_MEMBER) as source, extracted.open('wb') as target:
            shutil.copyfileobj(source, target)
        extracted.replace(DATA_PATH)


def load_data(n=None):
    """Load the local Sentiment140 file using only dashboard columns."""
    # Use the local dataset; download it if missing.
    _ensure_dataset()
    # Reuse the cache when it is up to date.
    if n is None and CACHE_PATH.exists() and CACHE_PATH.stat().st_mtime >= DATA_PATH.stat().st_mtime:
        return pd.read_pickle(CACHE_PATH)
    columns = ['target', 'id', 'date', 'flag', 'user', 'text']
    # Import the label, date and text columns for the dashboard.
    df = pd.read_csv(
        DATA_PATH,
        encoding='latin-1',
        names=columns,
        usecols=['target', 'date', 'text'],
        dtype={'target': 'int8', 'date': 'string', 'text': 'string'},
        nrows=n,
        on_bad_lines='skip',
    )
    # Parse dates and remove invalid rows.
    dates = df.pop('date').str.replace(r'\s(?:PDT|PST)\s', ' ', regex=True)
    df['timestamp'] = pd.to_datetime(
        dates, format='%a %b %d %H:%M:%S %Y', errors='coerce'
    )
    df = df[df['text'].notna() & df['timestamp'].notna()].reset_index(drop=True)
    # Map original dataset labels; these are not VADER predictions.
    df['vader_label'] = df['target'].map({0: 'negative', 4: 'positive'}).astype('category')
    df['vader_score'] = df['target'].map({0: -1.0, 4: 1.0}).astype('float32')
    if n is None:
        with TemporaryDirectory(dir=CACHE_PATH.parent) as staging:
            cached = Path(staging) / CACHE_PATH.name
            df.to_pickle(cached)
            cached.replace(CACHE_PATH)
    return df
