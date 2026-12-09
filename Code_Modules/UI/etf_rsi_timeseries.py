from datetime import datetime
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

WINDOWS = (14, 20, 50, 200)


def rsi_series_from_closes(closes: pd.Series, window: int) -> pd.Series:
    s = pd.to_numeric(closes, errors="coerce").dropna()
    if len(s) <= window:
        return pd.Series(dtype=float)
    delta = s.diff()
    gain = delta.clip(lower=0.0).rolling(window=window, min_periods=window).mean()
    loss = (-delta.clip(upper=0.0)).rolling(window=window, min_periods=window).mean()
    rs = gain / loss.replace(0.0, pd.NA)
    return 100.0 - (100.0 / (1.0 + rs))


@st.cache_data(ttl=900, show_spinner="Fetching latest RSI time series...")
def fetch_ticker_rsi_history(ticker: str, period: str = "2y", refresh_nonce: int = 0) -> pd.DataFrame:
    _ = refresh_nonce
    sym = ticker.strip().upper()
    df = yf.download(sym, period=period, interval="1d", auto_adjust=True, progress=False)
    if df is None or df.empty:
        return pd.DataFrame()

    closes = df["Close"].squeeze() if "Close" in df.columns else pd.Series(dtype=float)
    out = pd.DataFrame(index=closes.index)
    for w in WINDOWS:
        out[f"RSI {w}d"] = rsi_series_from_closes(closes, w)
    return out.dropna(how="all")


def render_multi_window_rsi_chart(
    ticker: str,
    label: str | None = None,
    lookback_bars: int = 130,
    key_prefix: str = "rsi_ts",
) -> None:
    nonce_key = f"{key_prefix}_{ticker}_nonce"
    ts_key = f"{key_prefix}_{ticker}_updated"
    st.session_state.setdefault(nonce_key, 0)
    st.session_state.setdefault(ts_key, datetime.now().strftime("%H:%M:%S"))

    c_head, c_btn = st.columns([5, 2])
    with c_head:
        st.caption(f"Last refreshed: {st.session_state[ts_key]}")
    with c_btn:
        if st.button("Refresh RSI", key=f"{key_prefix}_{ticker}_btn", width="stretch"):
            st.session_state[nonce_key] += 1
            st.session_state[ts_key] = datetime.now().strftime("%H:%M:%S")
            st.rerun()

    hist = fetch_ticker_rsi_history(ticker, period="2y", refresh_nonce=st.session_state[nonce_key])
    if hist.empty:
        st.warning(f"No RSI history available for {ticker}.")
        return

    plot_df = hist.tail(lookback_bars)
    latest_date = plot_df.index[-1].strftime("%Y-%m-%d")
    title_text = f"{label or ticker} RSI Time Series (14d / 20d / 50d / 200d) — Latest: {latest_date}"

    fig = go.Figure()
    for col in [f"RSI {w}d" for w in WINDOWS]:
        if col in plot_df.columns:
            fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df[col], mode="lines", name=col))

    for level in (30, 50, 70):
        fig.add_hline(y=level, line_dash="dot", opacity=0.6)

    fig.update_layout(
        title=title_text,
        xaxis_title="Date",
        yaxis_title="RSI (0–100)",
        yaxis=dict(range=[0, 100]),
        hovermode="x unified",
        height=440,
    )
    st.plotly_chart(fig, width="stretch", key=f"{key_prefix}_{ticker}_plot")