from html import escape
from pathlib import Path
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

ASSET_ROOT = Path(__file__).resolve().parents[1] / 'assets'
st.set_page_config(
    page_title='Pulse | Reputation Intelligence',
    page_icon=Image.open(ASSET_ROOT / 'pulse-logo.png'),
    layout='wide',
)
stylesheet = (ASSET_ROOT / 'dashboard.css').read_text(encoding='utf-8-sig')
st.markdown(f'<style>{stylesheet}</style>', unsafe_allow_html=True)

COLORS = {'positive':'#57e3b2', 'neutral':'#7d8aa8', 'negative':'#ff7185'}
INK = '#dce7f5'
GRID = 'rgba(148, 163, 184, 0.10)'


ICONS = {
    'pulse': '<path d="M3 12h4l3-7 4 14 3-7h4"/>',
    'grid': '<rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/>',
    'calendar': '<rect x="3" y="5" width="18" height="16" rx="3"/><path d="M7 3v4m10-4v4M3 11h18"/>',
    'shield': '<path d="M12 3 3 7v5c0 5 9 9 9 9s9-4 9-9V7l-9-4Z"/><path d="m8 12 3 3 5-6"/>',
    'trend': '<path d="m3 17 6-6 4 4 8-10M15 5h6v6"/>',
    'message': '<path d="M21 11a8 8 0 0 1-8 8H5l-3 3V11a8 8 0 0 1 8-8h3a8 8 0 0 1 8 8Z"/><path d="M7 9h9M7 13h6"/>',
}


def icon(name):
    return f'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{ICONS[name]}</svg>'


def panel_heading(number, title, subtitle, glyph):
    st.markdown(f'<div class="panel-heading"><div><div class="panel-kicker">{number} / ANALYTICS</div><h3>{title}</h3><p>{subtitle}</p></div><span class="panel-icon">{icon(glyph)}</span></div>', unsafe_allow_html=True)


def section_intro(number, title, subtitle, glyph):
    st.markdown(
        f'<div class="section-intro"><div><span>{number} / WORKSPACE</span><h2>{title}</h2><p>{subtitle}</p></div>'
        f'<i>{icon(glyph)}</i></div>', unsafe_allow_html=True)


def sparkline(values, color):
    values = list(values)
    if len(values) < 2:
        return '<div class="spark-empty">Trend requires at least two dated days</div>'
    low, high = min(values), max(values)
    scale = max(high-low, 1)
    points = ' '.join(f'{i*240/(len(values)-1):.1f},{39-(value-low)/scale*32:.1f}' for i,value in enumerate(values))
    return f'<svg class="sparkline" viewBox="0 0 240 48" preserveAspectRatio="none" aria-hidden="true"><polyline points="{points}" fill="none" stroke="{color}" stroke-width="2" vector-effect="non-scaling-stroke" stroke-linecap="round" stroke-linejoin="round"/></svg>'


def chart(fig, height=320, hovermode='x unified'):
    fig.update_layout(
        template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        height=height, hovermode=hovermode, dragmode=False,
        font=dict(color='#8392aa', size=11, family='Inter, ui-sans-serif, system-ui, sans-serif'),
        margin=dict(l=10, r=12, t=32, b=14),
        legend=dict(orientation='h', y=1.14, x=0, title_text='', font_size=10,
                    bgcolor='rgba(0,0,0,0)', itemclick=False, itemdoubleclick=False),
        hoverlabel=dict(bgcolor='#121c2a', bordercolor='#2b3a50', font=dict(color=INK, size=12)),
        xaxis=dict(showgrid=False, zeroline=False, title_text='', tickfont=dict(color='#708097')),
        yaxis=dict(gridcolor=GRID, zeroline=False, title_text='', tickfont=dict(color='#708097')),
    )
    st.plotly_chart(fig, width='stretch', config={
        'displaylogo': False, 'displayModeBar': 'hover', 'scrollZoom': False,
        'modeBarButtonsToRemove': ['select2d', 'lasso2d', 'autoScale2d'],
    })


@st.cache_data(show_spinner=False)
def load_full_sentiment140():
    # Load the full Sentiment140 dataset.
    return data_loader.load_data()


with st.sidebar:
    st.markdown(f'<div class="brand-lockup"><span class="brand-symbol">{icon("pulse")}</span><div class="brand-name">pulse<span>INTELLIGENCE PLATFORM</span></div></div><div class="workspace-card"><span class="workspace-avatar">P</span><div>Reputation workspace<small>Sentiment &amp; brand monitoring</small></div></div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-heading"><span>01</span> DATASET</div>', unsafe_allow_html=True)
    st.markdown('<div class="dataset-card"><strong>Sentiment140</strong><span>1,600,000 historical tweets</span><small>Original positive / negative labels</small></div>', unsafe_allow_html=True)
    with st.spinner('Loading the local Sentiment140 dataset…'):
        df = load_full_sentiment140()
    st.divider()
    st.markdown('<div class="sidebar-heading"><span>02</span> ANALYSIS FILTERS</div>', unsafe_allow_html=True)
    sector = st.selectbox('Topic / sector', ['All topics'] + list(config.BRAND_KEYWORDS))
    scoped = a.match_keywords(df, config.BRAND_KEYWORDS[sector]) if sector != 'All topics' else df
    keywords = st.text_input('Mention keywords', placeholder='e.g. delay, support', help='Comma-separated keywords; matches any keyword, case-insensitively.')
    scoped = a.match_keywords(scoped, keywords.split(','))
    dated = scoped['timestamp'].dropna()
    start = end = None
    if not dated.empty:
        minimum, maximum = dated.min().date(), dated.max().date()
        window = st.date_input('Analysis window', value=(minimum,maximum), min_value=minimum, max_value=maximum)
        if len(window) != 2:
            st.info('Select both a start and end date.')
            st.stop()
        start, end = map(pd.Timestamp, window)
        if start.date() == minimum and end.date() == maximum:
            current = scoped
        else:
            current = scoped[scoped['timestamp'].ge(start) & scoped['timestamp'].lt(end+pd.Timedelta(days=1))]
        span = end - start + pd.Timedelta(days=1)
        previous = scoped[scoped['timestamp'].ge(start-span) & scoped['timestamp'].lt(start)].copy()
    else:
        current, previous = scoped.copy(), scoped.iloc[:0].copy()
    if st.button('Refresh data', width='stretch'):
        st.cache_data.clear()
        st.rerun()

window_label = f'{start:%d %b} – {end:%d %b %Y}' if start is not None else 'All available mentions'

st.markdown('<div class="workspace-topbar"><div class="breadcrumb">Sentiment140 <span>/</span> <strong>Reputation analysis</strong></div><div class="source-tag"><i></i>Local dataset</div></div>', unsafe_allow_html=True)
st.markdown('<div class="page-heading"><span class="page-kicker">ENTERPRISE SENTIMENT ANALYSIS</span><h1>Reputation <span>overview</span></h1><p>Positive and negative public sentiment from the Sentiment140 dataset.</p></div>', unsafe_allow_html=True)

st.markdown(f'<div class="scope-strip"><span class="scope-date">{icon("calendar")}<strong>{escape(window_label)}</strong></span><span><b>Topic</b> {escape(sector)}</span><span><b>Records in view</b> {len(current):,}</span></div>', unsafe_allow_html=True)

if current.empty:
    st.info('No tweets match these filters. Adjust the topic, keywords or date range.')
    st.stop()

m, old = a.metrics(current), a.metrics(previous)
daily = a.daily_metrics(current)
daily_scores = current.dropna(subset=['timestamp']).groupby(current['timestamp'].dt.floor('D'))['vader_score'].mean()
values = [daily['total'], daily['positive'], daily['negative'], daily_scores] if not daily.empty else [[],[],[],[]]
colors = ['#95b7ff', COLORS['positive'], COLORS['negative'], '#b8a5ed']
specs = [
    ('Total mentions', f"{m['total']:,}", f"{m['total']-old['total']:+,} vs prior window" if old['total'] else None, 'normal'),
    ('Positive sentiment', f"{m['positive']:.1f}%", f"{m['positive']-old['positive']:+.1f} pp" if old['total'] else None, 'normal'),
    ('Negative sentiment', f"{m['negative']:.1f}%", f"{m['negative']-old['negative']:+.1f} pp" if old['total'] else None, 'inverse'),
    ('Sentiment index', f"{m['score']:+.2f}", f"{m['score']-old['score']:+.2f}" if old['total'] else None, 'normal'),
]
cols = st.columns(4)
for index, (label, value, delta, delta_color) in enumerate(specs):
    with cols[index], st.container(key=f'kpi_{index}'):
        st.metric(label, value, delta, delta_color=delta_color)
        st.markdown(sparkline(values[index], colors[index]), unsafe_allow_html=True)
st.markdown('<div class="metrics-note">The original dataset labels each tweet as positive or negative. The sentiment index ranges from -1 to +1. Changes compare the prior equal-length window when available.</div>', unsafe_allow_html=True)

if not daily.empty:
    peak = daily.loc[daily['total'].idxmax()]
    daily = daily.assign(positive_pct=daily['positive'].div(daily['total']).mul(100))
    daily['positive_7d'] = daily['positive_pct'].rolling(7, min_periods=1).mean()
    best = daily.loc[daily['positive_pct'].idxmax()]
    balance_label = 'positive' if m['score'] > .02 else 'negative' if m['score'] < -.02 else 'balanced'
    balance_tone = 'good' if balance_label == 'positive' else 'bad' if balance_label == 'negative' else 'neutral'
    st.markdown(
        f'<div class="insight-rail">'
        f'<div class="insight-lead"><span class="live-dot"></span><div><small>EXECUTIVE READ</small><strong>Conversation is <em class="{balance_tone}">{balance_label}</em></strong></div></div>'
        f'<div class="insight-item"><small>PEAK ACTIVITY</small><strong>{int(peak["total"]):,} tweets</strong><span>{peak["day"]:%d %b %Y}</span></div>'
        f'<div class="insight-item"><small>STRONGEST POSITIVE DAY</small><strong>{best["positive_pct"]:.1f}% positive</strong><span>{best["day"]:%d %b %Y}</span></div>'
        f'<div class="insight-item"><small>DATA COVERAGE</small><strong>{len(daily)} active days</strong><span>{len(current):,} records analyzed</span></div>'
        f'</div>', unsafe_allow_html=True)

if scoped['timestamp'].isna().any():
    st.caption(f"{scoped['timestamp'].isna().sum():,} mentions have missing or invalid dates. Date-filtered views exclude them; undated datasets support overall analysis only.")

overview, explorer, compare, lab = st.tabs(['Overview', 'Tweets', 'Compare topics', 'Analyze text'])
with overview:
    left, right = st.columns([2,1])
    with left, st.container(border=True, key='trend_panel'):
        panel_heading('01', 'Conversation volume', 'Daily tweet activity, separated by original sentiment label', 'trend')
        if daily.empty:
            st.info('Add a date column to see trends.')
        else:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=daily['day'], y=daily['positive'], name='Positive', mode='lines',
                                     stackgroup='volume', line=dict(color=COLORS['positive'], width=1.6),
                                     fillcolor='rgba(87,227,178,.22)',
                                     hovertemplate='<b>%{x|%d %b %Y}</b><br>Positive: %{y:,.0f}<extra></extra>'))
            fig.add_trace(go.Scatter(x=daily['day'], y=daily['negative'], name='Negative', mode='lines',
                                     stackgroup='volume', line=dict(color=COLORS['negative'], width=1.6),
                                     fillcolor='rgba(255,113,133,.19)',
                                     hovertemplate='<b>%{x|%d %b %Y}</b><br>Negative: %{y:,.0f}<extra></extra>'))
            fig.add_vline(x=peak['day'].timestamp() * 1000, line_width=1, line_dash='dot', line_color='rgba(255,255,255,.28)')
            fig.add_annotation(x=peak['day'], y=peak['total'], text='Peak activity', showarrow=True,
                               arrowcolor='#5d6d84', font=dict(size=10, color='#a8b5c8'), ax=0, ay=-34)
            chart(fig, 330)
    with right, st.container(border=True, key='mix_panel'):
        panel_heading('02', 'Sentiment split', 'Overall balance in the selected scope', 'pulse')
        counts = current['vader_label'].value_counts().reindex(['positive', 'negative'], fill_value=0)
        fig = go.Figure(go.Pie(labels=[s.title() for s in counts.index], values=counts.values, hole=.76,
                               sort=False, direction='clockwise',
                               marker=dict(colors=[COLORS[s] for s in counts.index], line=dict(color='#121b28', width=4)),
                               textinfo='percent', textposition='outside', textfont=dict(size=12, color=INK),
                               hovertemplate='<b>%{label}</b><br>%{value:,.0f} tweets<br>%{percent}<extra></extra>'))
        fig.update_layout(showlegend=False, annotations=[dict(text=f'<span style="font-size:11px;color:#718096">INDEX</span><br><b>{m["score"]:+.2f}</b>', x=.5, y=.5, font=dict(size=23,color=INK),showarrow=False)])
        chart(fig, 330, 'closest')
    st.markdown('<div class="section-spacer"></div>', unsafe_allow_html=True)
    left, right = st.columns([1,1])
    with left, st.container(border=True, key='topics_panel'):
        panel_heading('03', 'Language signals', 'Most frequent words within each sentiment group', 'message')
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
            fig.update_xaxes(tickformat='~s', showgrid=True, gridcolor=GRID, zeroline=True, zerolinecolor='rgba(255,255,255,.28)')
            chart(fig, 390, 'closest')
        st.caption('Counts use a fixed sample of up to 20,000 tweets per sentiment for responsive analysis.')
    with right, st.container(border=True, key='channels_panel'):
        panel_heading('04', 'Sentiment momentum', 'Daily positive share with a seven-day rolling signal', 'grid')
        if daily.empty:
            st.info('Add a date column to see sentiment momentum.')
        else:
            fig = go.Figure()
            fig.add_hrect(y0=50, y1=100, fillcolor='rgba(87,227,178,.035)', line_width=0)
            fig.add_hrect(y0=0, y1=50, fillcolor='rgba(255,113,133,.035)', line_width=0)
            fig.add_hline(y=50, line_dash='dot', line_color='rgba(255,255,255,.22)', annotation_text='Balanced 50%', annotation_position='top left', annotation_font_color='#718096')
            fig.add_trace(go.Scatter(x=daily['day'], y=daily['positive_pct'], name='Daily positive', mode='lines',
                                     line=dict(color='rgba(125,148,180,.45)', width=1),
                                     hovertemplate='<b>%{x|%d %b %Y}</b><br>Positive share: %{y:.1f}%<extra></extra>'))
            fig.add_trace(go.Scatter(x=daily['day'], y=daily['positive_7d'], name='7-day signal', mode='lines',
                                     line=dict(color='#b9a7ff', width=3),
                                     hovertemplate='<b>%{x|%d %b %Y}</b><br>7-day positive: %{y:.1f}%<extra></extra>'))
            fig.update_yaxes(range=[0,100], ticksuffix='%')
            chart(fig, 390)
        st.caption('Above 50% means positive tweets outnumber negative tweets for that period.')

with explorer:
    section_intro('02', 'Tweet explorer', 'Search, verify, and export the records behind the dashboard.', 'message')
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
    section_intro('03', 'Topic comparison', 'Compare two keyword groups within the selected date range. Groups may overlap.', 'grid')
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
        st.download_button('↓ Export comparison', comparison.to_csv(index=False).encode(), 'pulse_comparison.csv','text/csv')

# Manual sentiment analysis with VADER.
with lab:
    section_intro('04', 'Text analyzer', 'Test a new sentence and inspect the analyzer result instantly.', 'pulse')
    text = st.text_area('Mention text', placeholder='Paste a review, support message or social post…', max_chars=10000)
    if st.button('Analyze sentiment', type='primary'):
        if not text.strip():
            st.info('Enter some text to analyze.')
        else:
            # Clean and analyze the entered text.
            result = a.prepare_data(pd.DataFrame({'text':[text]})).iloc[0]
            st.metric('Sentiment', result['vader_label'].title())
            st.metric('VADER compound score', f'{result["vader_score"]:+.3f}')
    st.info('VADER is an English lexicon-based analyzer. Sarcasm, domain-specific language and non-English text may be misclassified. Scores describe text sentiment, not model confidence.')

st.markdown(f'<div class="footer"><span>{icon("pulse")}<strong>pulse</strong> / Reputation intelligence</span><span>Sentiment140 labels · VADER only for manual text analysis</span></div>', unsafe_allow_html=True)
