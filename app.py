import streamlit as st
import yfinance as yf
import pandas as pd
from prophet import Prophet
import plotly.graph_objects as go
import sqlite3
from stocknews import StockNews
from streamlit_autorefresh import st_autorefresh

# --- CONFIGURAZIONE DATABASE ---
conn = sqlite3.connect('watchlist.db', check_same_thread=False)
c = conn.cursor()
c.execute('CREATE TABLE IF NOT EXISTS stocks (ticker TEXT PRIMARY KEY)')
conn.commit()

# --- CONFIGURAZIONE PAGINA ---
st.set_page_config(page_title="AI Geopolitical Advisor", layout="wide")
st.markdown("""
    <style>
    .stApp { background-color: #000000; color: white; }
    header {visibility: hidden;}
    .reportview-container .main .block-container { padding-top: 1rem; }
    </style>
    """, unsafe_allow_html=True)

# Aggiornamento automatico ogni 30 secondi
st_autorefresh(interval=30 * 1000, key="datarefresh")

# --- SIDEBAR: GESTIONE ASSET ---
st.sidebar.title("🤖 AI ADVISOR PRO")
st.sidebar.markdown("---")

c.execute('SELECT ticker FROM stocks')
saved_tickers = [row[0] for row in c.fetchall()] 
selected_ticker = st.sidebar.selectbox("Asset sotto analisi", saved_tickers if saved_tickers else ["BTC-USD"])

new_t = st.sidebar.text_input("Aggiungi Ticker (es: NVDA, ETH-USD)").strip().upper()
if st.sidebar.button("➕ Aggiungi"):
    if new_t:
        try:
            c.execute('INSERT INTO stocks (ticker) VALUES (?)', (new_t,))
            conn.commit()
            st.rerun()
        except: st.sidebar.error("Già presente")

if st.sidebar.button("🗑️ Elimina Asset Selezionato"):
    c.execute('DELETE FROM stocks WHERE ticker = ?', (selected_ticker,))
    conn.commit()
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.markdown("### 🌐 Scenario Geopolitico Reale")
st.sidebar.caption("📅 21 Aprile 2026")
st.sidebar.warning("⚠️ Tensioni Stretto di Hormuz")
st.sidebar.info("🏛️ Simposio Banca d'Italia")
st.sidebar.error("📈 Inflazione Global: Alert")

# --- FUNZIONI DI ANALISI ---
@st.cache_data(ttl=30)
def load_and_analyze(ticker):
    # Scarichiamo 2 anni di dati per la proiezione a 3 mesi
    data = yf.download(ticker, period="2y", interval="1d", progress=False)
    if isinstance(data.columns, pd.MultiIndex): data.columns = data.columns.get_level_values(0)
    df = data.reset_index()
    
    # Indicatori Tecnici
    df['SMA50'] = df['Close'].rolling(window=50).mean()
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    df['RSI'] = 100 - (100 / (1 + (gain / loss)))
    return df

def get_geopolitical_sentiment(ticker):
    try:
        sn = StockNews(ticker, save_news=False)
        df_news = sn.get_stock_news()
        if not df_news.empty:
            return df_news['sentiment'].head(10).mean()
        return 0
    except: return 0

# --- LOGICA PRINCIPALE ---
df = load_and_analyze(selected_ticker)

if not df.empty:
    # 1. Proiezione AI 90 Giorni
    df_ai = df[['Date', 'Close']].rename(columns={'Date': 'ds', 'Close': 'y'})
    df_ai['ds'] = df_ai['ds'].dt.tz_localize(None)
    m = Prophet(daily_seasonality=True, weekly_seasonality=True, yearly_seasonality=True).fit(df_ai)
    future = m.make_future_dataframe(periods=90)
    forecast = m.predict(future)

    # 2. Sentiment Geopolitico Reale
    with st.spinner("Analizzando il contesto mondiale..."):
        geo_impact = get_geopolitical_sentiment(selected_ticker)
        # L'AI corregge la proiezione in base alle news geopolitiche
        forecast['yhat'] = forecast['yhat'] * (1 + (geo_impact * 0.15))

    # --- VISUALIZZAZIONE ---
    st.title(f"📊 Terminale Predittivo: {selected_ticker}")
    
    # Panel Consigli
    last_p = float(df['Close'].iloc[-1])
    target_3m = float(forecast['yhat'].iloc[-1])
    current_rsi = float(df['RSI'].iloc[-1])
    diff_perc = ((target_3m / last_p) - 1) * 100

    col_advice, col_stats = st.columns([2, 1])

    with col_advice:
        st.subheader("📢 Verdetto Strategico AI")
        # Logica decisionale Geopolitica + Tecnica
        if diff_perc > 10 and current_rsi < 45 and geo_impact > -0.05:
            st.success(f"🚀 **SEGNALE: STRONG BUY**\n\nL'AI prevede un rialzo del {diff_perc:.1f}% a 90 giorni. La situazione geopolitica è stabile e l'RSI indica che il prezzo è vantaggioso.")
        elif geo_impact < -0.15:
            st.error(f"🔴 **SEGNALE: RISCHIO GEOPOLITICO ELEVATO**\n\nAttenzione: Tensioni globali rilevate nelle news. Anche se l'AI è positiva, il rischio di crolli improvvisi è alto. NON COMPRARE ORA.")
        elif current_rsi > 70:
            st.warning(f"⚠️ **SEGNALE: IPER-COMPRATO (NON COMPRARE)**\n\nIl prezzo è salito troppo velocemente. Attendi uno storno tecnico prima di entrare.")
        else:
            st.info(f"⏳ **SEGNALE: HOLD / ATTENDERE**\n\nAnalisi neutrale. Previsione 90gg: {diff_perc:.1f}%. Il mercato non mostra segnali di ingresso sicuri.")

    with col_stats:
        st.metric("Prezzo Attuale", f"{last_p:,.2f}", f"{df['Close'].iloc[-1] - df['Close'].iloc[-2]:.2f}")
        st.metric("Target AI (90gg)", f"{target_3m:,.2f}", f"{diff_perc:.2f}%")
        st.metric("Sentiment News", "Positivo" if geo_impact > 0 else "Negativo", f"{geo_impact:.2f}")

    # Grafico TradingView Style
    fig = go.Figure()
    df_plot = df.tail(120)
    fig.add_trace(go.Candlestick(x=df_plot['Date'], open=df_plot['Open'], high=df_plot['High'], low=df_plot['Low'], close=df_plot['Close'], name="Market"))
    
    # Linea AI 90gg
    f_future = forecast[forecast['ds'] > df_ai['ds'].max()]
    fig.add_trace(go.Scatter(x=f_future['ds'], y=f_future['yhat'], line=dict(color='#3d94ff', width=3, dash='dot'), name="AI 90-Day Projection"))

    fig.update_layout(template="plotly_dark", height=600, xaxis_rangeslider_visible=False, paper_bgcolor='black', plot_bgcolor='black', yaxis=dict(side="right", gridcolor="#1f2937"))
    st.plotly_chart(fig, use_container_width=True)

    # News Feed in tempo reale
    with st.expander("🌍 Notizie analizzate dall'AI"):
        try:
            sn = StockNews(selected_ticker, save_news=False)
            news_df = sn.get_stock_news()
            st.table(news_df[['title', 'sentiment']].head(5))
        except:
            st.write("Nessun dato geopolitico rilevante al momento.")

else:
    st.error("Inserisci un Ticker valido per iniziare (es: BTC-USD o NVDA)")

