"""Run the same reputation analysis outside the dashboard."""
import argparse
from pathlib import Path
import pandas as pd
import analytics
from crisis_detector import CrisisDetector
from visualizer import SentimentVisualizer


def run_pipeline():
    parser = argparse.ArgumentParser(description='Analyze reputation mentions; defaults to clearly labeled demo data.')
    parser.add_argument('--csv', type=Path, help='CSV containing text and optional date, brand, sector, source columns')
    parser.add_argument('--output', type=Path, default=Path('outputs'))
    args = parser.parse_args()
    raw = pd.read_csv(args.csv) if args.csv else analytics.demo_data()
    if 'text' not in raw:
        parser.error('CSV must have a text column')
    date_column = next((column for column in ['timestamp', 'date'] if column in raw), None)
    df = analytics.prepare_data(raw, date_column=date_column)
    args.output.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output / 'analyzed_mentions.csv', index=False)
    detector = CrisisDetector()
    detector.analyze_for_crisis(df)
    detector.print_alerts()
    SentimentVisualizer(args.output).create_all_visualizations(df)
    print(f'Source: {args.csv or "synthetic demo data"}. Analyzed {len(df):,} mentions. Outputs: {args.output.resolve()}')


if __name__ == '__main__':
    run_pipeline()
