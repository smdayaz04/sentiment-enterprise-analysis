from base64 import b64encode
from html import escape
from pathlib import Path
from zipfile import BadZipFile
import sys
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analytics as a
import config
import data_loader
from warehouse_pipeline import SAMPLE_PATH

ASSET_ROOT = Path(__file__).resolve().parents[1] / 'assets'
LOGO_PATH = ASSET_ROOT / 'toneline-logo.png'
st.set_page_config(
    page_title='Toneline | Reputation Intelligence',
    page_icon=Image.open(LOGO_PATH),
    layout='wide',
)
stylesheet = (ASSET_ROOT / 'dashboard.css').read_text(encoding='utf-8-sig')
st.markdown(f'<style>{stylesheet}</style>', unsafe_allow_html=True)
st.html(ASSET_ROOT / 'pointer-glow.html', unsafe_allow_javascript=True)

COLORS = {'positive': '#006e57', 'neutral': '#655f70', 'negative': '#bd425b'}
INK = '#21162a'
GRID = '#e9e2ed'


def panel(title, description):
    st.markdown(f'<div class="panel-heading"><h3>{title}</h3><p>{description}</p></div>', unsafe_allow_html=True)


def chart(fig, height=320, hovermode='x unified'):
    fig.update_layout(
        template='plotly_white', paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        height=height, hovermode=hovermode, dragmode=False,
        font=dict(color='#655f70', size=11, family='Inter, ui-sans-serif, system-ui, sans-serif'),
        margin=dict(l=10, r=12, t=32, b=14),
        legend=dict(orientation='h', y=1.14, x=0, title_text='', font_size=10,
                    bgcolor='rgba(0,0,0,0)', itemclick=False, itemdoubleclick=False),
        hoverlabel=dict(bgcolor='#ffffff', bordercolor='#d9cfe2', font=dict(color=INK, size=12)),
        xaxis=dict(showgrid=False, zeroline=False, title_text='', tickfont=dict(color='#655f70')),
        yaxis=dict(gridcolor=GRID, zeroline=False, title_text='', tickfont=dict(color='#655f70')),
    )
    st.plotly_chart(fig, width='stretch', theme=None, config={
        'displaylogo': False, 'displayModeBar': 'hover', 'scrollZoom': False,
        'modeBarButtonsToRemove': ['select2d', 'lasso2d', 'autoScale2d'],
    })


@st.cache_resource(show_spinner=False)
def load_full_sentiment140():
    # Dashboard filters treat this shared frame as read-only.
    return data_loader.load_data()


@st.cache_data(show_spinner=False)
def load_sample():
    sample = pd.read_csv(SAMPLE_PATH)
    return pd.DataFrame({
        'timestamp': pd.to_datetime(sample['tweet_date']),
        'text': sample['tweet_text'],
        'vader_label': sample['source_label'].map({0: 'negative', 4: 'positive'}),
        'vader_score': sample['source_label'].map({0: -1.0, 4: 1.0}),
    })


brand_logo = b64encode(LOGO_PATH.read_bytes()).decode('ascii')
brand_image = f'data:image/png;base64,{brand_logo}'
st.markdown(
    f'<div class="masthead"><span class="brand-name"><img src="{brand_image}" alt="">Toneline</span>'
    '<span>Sentiment intelligence</span></div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="hero"><div class="hero-copy"><h1>Reputation<br>overview<span>.</span></h1>'
    '<p>Explore what people said, how sentiment shifted, and which topics drove the conversation.</p></div>'
    '<div class="hero-art" aria-hidden="true">'
    '<span class="hero-glow"></span>'
    '<span class="hero-orbit"></span><span class="hero-orbit"></span>'
    '<span class="hero-orbit"></span>'
    f'<img class="hero-logo" src="{brand_image}" alt="">'
    '</div></div>',
    unsafe_allow_html=True,
)

with st.container(key='filters'):
    source, topic, search, dates = st.columns([1, 1, 1.3, 1.55])
    source_options = ['Sample (200 tweets)', 'Full archive']
    selected = source.selectbox(
        'Dataset', source_options,
        help='Full archive downloads about 78 MiB on first use. Later visits reuse the local cache.',
    )
    try:
        download_needed = selected == 'Full archive' and not data_loader.DATA_PATH.exists()
        message = 'Downloading the full archive. This may take a minute…' if download_needed else 'Loading Sentiment140…'
        with st.spinner(message):
            df = load_full_sentiment140() if selected == 'Full archive' else load_sample()
    except (OSError, ValueError, BadZipFile) as error:
        st.error(f'Could not load Sentiment140. Try again or select the bundled sample. {error}')
        st.stop()

    sector = topic.selectbox('Topic', ['All topics', *config.BRAND_KEYWORDS])
    keywords = search.text_input('Keywords', placeholder='e.g. delay, support', help='Separate alternatives with commas.')
    scoped = a.match_keywords(df, config.BRAND_KEYWORDS[sector]) if sector != 'All topics' else df
    terms = [term.strip() for term in keywords.split(',') if term.strip()]
    if terms:
        scoped = a.match_keywords(scoped, terms)

    minimum, maximum = df['timestamp'].min().date(), df['timestamp'].max().date()
    window = dates.date_input(
        'Date range', value=(minimum, maximum), min_value=minimum, max_value=maximum,
        key=f'window_{selected}',
    )
    if len(window) != 2:
        st.info('Select both a start and end date.')
        st.stop()
    start, end = map(pd.Timestamp, window)
    span = end - start + pd.Timedelta(days=1)
    timestamp = scoped['timestamp']
    current = scoped if window == (minimum, maximum) else scoped[
        timestamp.ge(start) & timestamp.lt(end + pd.Timedelta(days=1))
    ]
    previous = scoped[timestamp.ge(start - span) & timestamp.lt(start)]

overview, explorer, compare, lab, models = st.tabs(
    ['Overview', 'Tweet explorer', 'Compare topics', 'Analyze text', 'Models'],
)

with overview:
    m = a.metrics(current)
    has_comparison = selected == 'Full archive' and (start - span).date() >= minimum
    old = a.metrics(previous)
    daily = a.daily_metrics(current)
    metrics = st.columns(4)
    metrics[0].metric('Tweets', f"{m['total']:,}",
                      f"{m['total'] - old['total']:+,} vs prior period" if has_comparison else None)
    metrics[1].metric('Positive', f"{m['positive']:.1f}%" if m['total'] else '—',
                      f"{m['positive'] - old['positive']:+.1f} pp" if has_comparison and old['total'] and m['total'] else None)
    metrics[2].metric('Negative', f"{m['negative']:.1f}%" if m['total'] else '—',
                      f"{m['negative'] - old['negative']:+.1f} pp" if has_comparison and old['total'] and m['total'] else None,
                      delta_color='inverse')
    metrics[3].metric('Sentiment index', f"{m['score']:+.2f}" if m['total'] else '—',
                      help='Mean of the original labels mapped to +1 for positive and −1 for negative.')
    if selected == 'Sample (200 tweets)':
        st.caption('Preview uses a balanced 200-tweet sample. Select Full archive for population-level trends.')
    if daily.empty:
        st.info('No tweets match these filters.')
    else:
        peak = daily.loc[daily['total'].idxmax()]
        daily['positive_pct'] = daily['positive'].div(daily['total']).mul(100)
        daily['positive_7d'] = daily.rolling('7D', on='day')['positive_pct'].mean()

        left, right = st.columns([2,1])
        with left, st.container(border=True, key='trend_panel'):
            panel('Conversation volume', 'Daily tweet activity, separated by original sentiment label')
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=daily['day'], y=daily['positive'], name='Positive', mode='lines',
                                     stackgroup='volume', line=dict(color=COLORS['positive'], width=1.6),
                                     fillcolor='rgba(0,110,87,.19)',
                                     hovertemplate='<b>%{x|%d %b %Y}</b><br>Positive: %{y:,.0f}<extra></extra>'))
            fig.add_trace(go.Scatter(x=daily['day'], y=daily['negative'], name='Negative', mode='lines',
                                     stackgroup='volume', line=dict(color=COLORS['negative'], width=1.6),
                                     fillcolor='rgba(189,66,91,.15)',
                                     hovertemplate='<b>%{x|%d %b %Y}</b><br>Negative: %{y:,.0f}<extra></extra>'))
            fig.add_vline(x=peak['day'].isoformat(), line_width=1, line_dash='dot', line_color='rgba(76,54,95,.30)')
            fig.add_annotation(x=peak['day'], y=peak['total'], text='Peak activity', showarrow=True,
                               arrowcolor='#5d6d84', font=dict(size=10, color='#655f70'), ax=0, ay=-34)
            chart(fig, 330)
        with right, st.container(border=True, key='mix_panel'):
            panel('Sentiment split', 'Overall balance in the selected scope')
            counts = current['vader_label'].value_counts().reindex(['positive', 'negative'], fill_value=0)
            fig = go.Figure(go.Pie(labels=[s.title() for s in counts.index], values=counts.values, hole=.76,
                                   sort=False, direction='clockwise',
                                   marker=dict(colors=[COLORS[s] for s in counts.index], line=dict(color='#ffffff', width=4)),
                                   textinfo='percent', textposition='outside', textfont=dict(size=12, color=INK),
                                   hovertemplate='<b>%{label}</b><br>%{value:,.0f} tweets<br>%{percent}<extra></extra>'))
            fig.update_layout(showlegend=False, annotations=[dict(text=f'<span style="font-size:11px;color:#718096">INDEX</span><br><b>{m["score"]:+.2f}</b>', x=.5, y=.5, font=dict(size=23,color=INK),showarrow=False)])
            chart(fig, 330, 'closest')
        left, right = st.columns(2)
        with left, st.container(border=True, key='topics_panel'):
            panel('Language signals', 'Most frequent words within each sentiment group')
            negative_terms = a.top_terms(current, 'negative', 8).rename(columns={'Mentions':'Negative'})
            positive_terms = a.top_terms(current, 'positive', 8).rename(columns={'Mentions':'Positive'})
            if negative_terms.empty and positive_terms.empty:
                st.info('No frequent terms in this scope.')
            else:
                fig = go.Figure()
                if not negative_terms.empty:
                    neg = negative_terms.sort_values('Negative')
                    fig.add_trace(go.Bar(x=-neg['Negative'], y=neg['Topic'], orientation='h', name='Negative',
                                         marker=dict(color=COLORS['negative']), customdata=neg['Negative'],
                                         hovertemplate='<b>%{y}</b><br>Negative mentions: %{customdata:,}<extra></extra>'))
                if not positive_terms.empty:
                    pos = positive_terms.sort_values('Positive')
                    fig.add_trace(go.Bar(x=pos['Positive'], y=pos['Topic'], orientation='h', name='Positive',
                                         marker=dict(color=COLORS['positive']),
                                         hovertemplate='<b>%{y}</b><br>Positive mentions: %{x:,}<extra></extra>'))
                fig.update_layout(barmode='overlay', bargap=.35)
                fig.update_xaxes(tickformat='~s', showgrid=True, gridcolor=GRID, zeroline=True, zerolinecolor='rgba(76,54,95,.30)')
                chart(fig, 390, 'closest')
            st.caption('Counts use a fixed sample of up to 20,000 tweets per sentiment for responsive analysis.')
        with right, st.container(border=True, key='channels_panel'):
            panel('Sentiment momentum', 'Daily positive share with a seven-day rolling signal')
            fig = go.Figure()
            fig.add_hrect(y0=50, y1=100, fillcolor='rgba(87,227,178,.035)', line_width=0)
            fig.add_hrect(y0=0, y1=50, fillcolor='rgba(255,113,133,.035)', line_width=0)
            fig.add_hline(y=50, line_dash='dot', line_color='rgba(76,54,95,.25)', annotation_text='Balanced 50%', annotation_position='top left', annotation_font_color='#718096')
            fig.add_trace(go.Scatter(x=daily['day'], y=daily['positive_pct'], name='Daily positive', mode='lines',
                                     line=dict(color='rgba(125,148,180,.45)', width=1),
                                     hovertemplate='<b>%{x|%d %b %Y}</b><br>Positive share: %{y:.1f}%<extra></extra>'))
            fig.add_trace(go.Scatter(x=daily['day'], y=daily['positive_7d'], name='7-day signal', mode='lines',
                                     line=dict(color='#6540af', width=3),
                                     hovertemplate='<b>%{x|%d %b %Y}</b><br>7-day positive: %{y:.1f}%<extra></extra>'))
            fig.update_yaxes(range=[0,100], ticksuffix='%')
            chart(fig, 390)
            st.caption('Above 50% means positive tweets outnumber negative tweets for that period.')

with explorer:
    panel('Tweet explorer', 'Search, verify, and export the records behind the dashboard.')
    left, middle, right = st.columns([2,1,1])
    search = left.text_input('Search mention text', placeholder='Search the current analysis window…')
    labels = middle.multiselect('Sentiment', a.SENTIMENTS, default=a.SENTIMENTS)
    order = right.selectbox('Sort by', ['Newest first','Most negative','Most positive'])
    shown = a.match_keywords(current, [search])
    shown = shown[shown['vader_label'].isin(labels)]
    shown = shown.sort_values('timestamp' if order == 'Newest first' else 'vader_score', ascending=order == 'Most negative', na_position='last')
    st.caption(f'{len(shown):,} matching mentions')
    export_rows = shown.head(100000)
    st.download_button('↓ Export matching tweets', export_rows.to_csv(index=False).encode('utf-8'), 'sentiment140_filtered.csv','text/csv')
    if len(shown) > len(export_rows):
        st.caption('Export is limited to the first 100,000 matching rows to keep the app responsive.')
    view = st.radio('Display', ['Cards','Table'], horizontal=True)
    if view == 'Table':
        st.dataframe(shown[['timestamp','text','vader_label']], hide_index=True, width='stretch')
    elif shown.empty:
        st.info('No mentions match this search.')
    else:
        page = st.number_input('Page', min_value=1, max_value=max(1,(len(shown)+9)//10), value=1)
        for _, row in shown.iloc[(page-1)*10:page*10].iterrows():
            date = row['timestamp'].strftime('%d %b %Y · %H:%M') if pd.notna(row['timestamp']) else 'Undated'
            st.markdown(f'<div class="feed"><span class="pill" style="color:{COLORS[row["vader_label"]]}">{row["vader_label"]}</span><p>{escape(row["text"])}</p><div class="meta">Sentiment140 &nbsp; / &nbsp; {date}</div></div>', unsafe_allow_html=True)

with compare:
    panel('Topic comparison', 'Compare two keyword groups within the selected date range. Groups may overlap.')
    group1, group2 = st.columns(2)
    first = group1.text_input('Topic A keywords', placeholder='apple, iphone')
    second = group2.text_input('Topic B keywords', placeholder='google, android')
    groups = {name: a.match_keywords(current, words.split(',')) for name,words in [('Topic A',first),('Topic B',second)] if words.strip()}
    comparison = pd.DataFrame([{'Topic':name,'Mentions':len(group),'Positive %':a.metrics(group)['positive'],'Negative %':a.metrics(group)['negative'],'Sentiment index':a.metrics(group)['score']} for name,group in groups.items() if not group.empty])
    if comparison.empty:
        st.info('Enter keywords for Topic A and Topic B to compare them.')
    else:
        chart(px.bar(comparison,x='Topic',y=['Positive %','Negative %'],barmode='group',color_discrete_sequence=[COLORS['positive'],COLORS['negative']]))
        st.dataframe(comparison.round(2), hide_index=True, width='stretch')
        st.download_button('↓ Export comparison', comparison.to_csv(index=False).encode(), 'toneline_comparison.csv','text/csv')

# Manual sentiment analysis with VADER.
with lab:
    panel('Text analyzer', 'Test a new sentence and inspect the analyzer result instantly.')
    text = st.text_area('Mention text', placeholder='Paste a review, support message or social post…', max_chars=10000)
    if st.button('Analyze sentiment', type='primary'):
        if not text.strip():
            st.info('Enter some text to analyze.')
        else:
            # Clean and analyze the entered text.
            result = a.prepare_data(pd.DataFrame({'text':[text]})).iloc[0]
            st.metric('Sentiment', result['vader_label'].title())
            st.metric('VADER compound score', f'{result["vader_score"]:+.3f}')
    st.caption('VADER uses an English sentiment lexicon. Sarcasm and domain-specific language can affect the score.')

with models:
    panel('Model benchmark', 'Compare TF-IDF classifiers on the same held-out Sentiment140 tweets.')
    st.caption('The bundled benchmark uses 160 training tweets and 40 test tweets with a fixed stratified split.')
    if st.button('Run benchmark', type='primary'):
        try:
            from ml_models import train_and_compare
        except ModuleNotFoundError as error:
            if error.name != 'sklearn':
                raise
            st.info('Install requirements-ml.txt to run the benchmark.')
        else:
            with st.spinner('Training and evaluating both classifiers…'):
                st.session_state['benchmark_results'] = train_and_compare(results_path=None)

    if 'benchmark_results' in st.session_state:
        results = pd.DataFrame(st.session_state['benchmark_results'])
        st.dataframe(
            results[['model', 'accuracy', 'precision', 'recall', 'f1_score']],
            hide_index=True,
            width='stretch',
        )
        for result, column in zip(st.session_state['benchmark_results'], st.columns(2)):
            with column:
                st.markdown(f"**{result['model']}**")
                matrix = pd.DataFrame(
                    result['confusion_matrix'],
                    index=['Actual negative', 'Actual positive'],
                    columns=['Predicted negative', 'Predicted positive'],
                )
                st.dataframe(matrix, width='stretch')
