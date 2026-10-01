"""Shared deterministic reputation analytics."""
from collections import Counter
import random
import re
import pandas as pd
from text_cleaner import process_batch
from sentiment_analyzer import analyze_sentiment

SENTIMENTS = ['positive', 'neutral', 'negative']
BRANDS = {'Airlines': ['Skyline Air', 'AeroJet', 'CloudAir'],
          'Tech': ['Nexa', 'Orbit', 'Vertex'],
          'Finance': ['Atlas Bank', 'Summit Bank', 'Nova Pay'],
          'Food': ['Fresh Table', 'Urban Bite', 'Green Bowl']}


def demo_data():
    rng = random.Random(42)
    dates = pd.date_range(end=pd.Timestamp.now(tz='Asia/Kolkata').normalize().tz_localize(None), periods=60)
    phrases = {
        'positive': ['Love the excellent service at {brand}!', '{brand} is amazing, helpful support and a great experience.', 'Really happy with {brand}. Fast service and fantastic quality!'],
        'neutral': ['Checking the latest update from {brand}.', 'Anyone used {brand} this week?', 'An update about my {brand} account.'],
        'negative': ['Terrible service at {brand}. Still waiting, very disappointed.', '{brand} support is awful. Frustrating delays and no response.', 'Not happy with {brand}. Broken promises and poor quality.']}
    records = []
    for sector, brands in BRANDS.items():
        for day_index, day in enumerate(dates):
            for brand in brands:
                for _ in range(rng.randint(8, 19)):
                    risk = .53 if sector == 'Airlines' and day_index > 49 else .19
                    label = rng.choices(SENTIMENTS, weights=[1-risk-.22, .22, risk])[0]
                    records.append({'timestamp': day + pd.Timedelta(minutes=rng.randrange(1440)),
                                    'text': rng.choice(phrases[label]).format(brand=brand),
                                    'brand': brand, 'sector': sector, 'source': rng.choice(['Social', 'Reviews', 'Support'])})
    return pd.DataFrame(records)


def prepare_data(df, text_column='text', date_column=None):
    result = df.copy()
    result['text'] = result[text_column].fillna('').astype(str).str.strip()
    result = result[result['text'].ne('')].copy()
    if date_column:
        dates = result[date_column].astype(str).str.replace(r'\s(?:PDT|PST)\s', ' ', regex=True)
        result['timestamp'] = pd.to_datetime(dates, errors='coerce', utc=True, format='mixed').dt.tz_localize(None)
    else:
        result['timestamp'] = pd.NaT
    for column in ['brand', 'sector', 'source']:
        if column not in result:
            result[column] = 'Unspecified'
        result[column] = result[column].fillna('Unspecified').astype(str)
    return analyze_sentiment(process_batch(result)).reset_index(drop=True)


def match_keywords(df, keywords):
    terms = [term.strip() for term in keywords if term.strip()]
    if not terms:
        return df.copy()
    pattern = '|'.join(re.escape(term) for term in terms)
    return df[df['text'].str.contains(pattern, case=False, na=False)].copy()


def metrics(df):
    if df.empty:
        return {'total': 0, 'positive': 0., 'negative': 0., 'neutral': 0., 'score': 0.}
    result = {label: float(df['vader_label'].eq(label).mean() * 100) for label in SENTIMENTS}
    result.update(total=len(df), score=float(df['vader_score'].mean()))
    return result


def daily_metrics(df):
    dated = df.dropna(subset=['timestamp']).copy()
    if dated.empty:
        return pd.DataFrame(columns=['day', *SENTIMENTS, 'total', 'negative_pct'])
    dated['day'] = dated['timestamp'].dt.floor('D')
    daily = dated.groupby(['day', 'vader_label'], observed=True).size().unstack(fill_value=0).reindex(columns=SENTIMENTS, fill_value=0)
    daily['total'] = daily.sum(axis=1)
    daily['negative_pct'] = daily['negative'] / daily['total'] * 100
    return daily.reset_index()


def alerts(df, threshold=40, spike_threshold=15, minimum_volume=10):
    findings = []
    overall = metrics(df)
    if overall['total'] >= minimum_volume and overall['negative'] >= threshold:
        findings.append(('High negative sentiment', f"{overall['negative']:.1f}% of {overall['total']:,} mentions are negative (threshold {threshold}%)."))
    daily = daily_metrics(df)
    for index in range(1, len(daily)):
        row = daily.iloc[index]
        baseline = daily.iloc[max(0, index-7):index]
        if row['total'] < minimum_volume or baseline['total'].sum() < minimum_volume:
            continue
        change = row['negative_pct'] - baseline['negative'].sum() / baseline['total'].sum() * 100
        if change >= spike_threshold:
            findings.append(('Negative sentiment spike', f"{row['day']:%d %b %Y}: {row['negative_pct']:.1f}% negative, up {change:.1f} percentage points from the preceding observed days ({int(row['total'])} mentions)."))
    return findings


def top_terms(df, sentiment='negative', limit=12):
    stop = set('a about after again all am an and any are as at be because been before being below between both but by can could did do does doing down during each few for from further get had has have having he her here hers herself him himself his how i if in into is it its itself just like me more most my myself no nor not now of off on once only or other our ours ourselves out over own same she should so some such than that the their theirs them themselves then there these they this those through to too under until up very was we were what when where which while who whom why will with would you your yours yourself yourselves day work amp com http https www quot don doesn didn isn aren wasn weren won going got today really back time'.split())
    column = 'clean_text' if 'clean_text' in df else 'text'
    selected = df.loc[df['vader_label'].eq(sentiment), column]
    if len(selected) > 20000:
        selected = selected.sample(20000, random_state=42)
    words = re.findall(r'[a-z]{3,}', ' '.join(selected.astype(str)).lower())
    return pd.DataFrame(Counter(word for word in words if word not in stop).most_common(limit), columns=['Topic', 'Mentions'])
