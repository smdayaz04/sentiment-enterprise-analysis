import os
from pathlib import Path

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data"
SAVE_PATH = ROOT / "outputs"

os.makedirs(SAVE_PATH, exist_ok=True)

DATA_URL = "https://raw.githubusercontent.com/kaz-Anova/Sentiment140/master/training.1600000.processed.noemoticon.csv"

LIMITS = {'pos': 0.05, 'neg': -0.05}
NEG_LIMIT = 40 

BRAND_KEYWORDS = {
    'Customer service': ['service', 'support', 'help', 'reply', 'response', 'customer'],
    'Delivery': ['delivery', 'deliver', 'shipping', 'shipment', 'package', 'arrived', 'late'],
    'Product quality': ['product', 'quality', 'broken', 'works', 'damaged', 'excellent'],
    'Price and payment': ['price', 'cost', 'cheap', 'expensive', 'payment', 'pay', 'refund']
}
