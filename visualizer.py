from pathlib import Path
import plotly.express as px
from analytics import daily_metrics, top_terms


class SentimentVisualizer:
    def __init__(self, output_dir='outputs'):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def create_all_visualizations(self, df):
        counts = df['vader_label'].value_counts().rename_axis('Sentiment').reset_index(name='Mentions')
        figures = {'sentiment_distribution': px.pie(counts, names='Sentiment', values='Mentions', hole=.6)}
        daily = daily_metrics(df)
        if not daily.empty:
            figures['sentiment_timeline'] = px.line(daily, x='day', y=['positive','neutral','negative'])
        terms = top_terms(df)
        if not terms.empty:
            figures['negative_topics'] = px.bar(terms, x='Topic', y='Mentions')
        for name, figure in figures.items():
            figure.write_html(self.output_dir / f'{name}.html', include_plotlyjs=True)
        return figures
