"""Risk detection shared with the dashboard."""
from analytics import alerts, metrics, top_terms


class CrisisDetector:
    def __init__(self):
        self.alerts = []

    def calculate_sentiment_metrics(self, df, time_column='timestamp'):
        return metrics(df)

    def analyze_for_crisis(self, df, threshold=40, spike_threshold=15, minimum_volume=10):
        self.alerts = alerts(df, threshold, spike_threshold, minimum_volume)
        return self.alerts

    def print_alerts(self):
        if not self.alerts:
            print('No configured risk indicators triggered.')
        for title, detail in self.alerts:
            print(f'{title}: {detail}')

    def get_top_negative_keywords(self, df, n=10):
        return top_terms(df, limit=n)
