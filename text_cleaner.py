import re


def clean_tweet(text):
    """Keep negation and punctuation for VADER scoring."""
    if not isinstance(text, str):
        return ''
    return re.sub(r'\s+', ' ', re.sub(r'https?://\S+|www\.\S+|@\w+', '', text)).strip()


def process_batch(df):
    result = df.copy()
    result['clean_text'] = result['text'].apply(clean_tweet)
    return result
