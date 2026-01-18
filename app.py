import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import yfinance as yf

from streamlit_autorefresh import st_autorefresh

from signals import prepare_features, generate_trend_pullback_signals
from scoring import (
    compute_trade_score,
    compute_risk_plan,
    interpret_options_sentiment,
    summarize_score_reasons,
)
from options_sentiment import fetch_options_metrics

st.set_page_config(page_title="Jane Quant (Stocks)", layout="wide")

q = st.query_params
default_symbols = str(q.get("symbols", "TSLA")).upper()
default_tf = str(q.get("tf", "1W")).upper()
default_refresh = int(q.get("refresh", 30))

st.sidebar.title("Jane Quant (Stocks Only)")
symbols_raw = st.sidebar.text_input(
    "Symbols (comma-separated)",
    value=default_symbols,
    help="e.g., TSLA or TSLA,NVDA,SPY",
).strip().upper()

tf = st.sidebar.selectbox(
    "Timeframe",
    ["1D", "1W", "1M"],
    index=["1D", "1W", "1M"].index(default_tf) if default_tf in ["1D", "1W", "1M"] else 1,
)

auto_refresh = st.sidebar.checkbox("Auto refresh", value=True)
refresh_sec = st.sidebar.slider("Refresh every (seconds)", 10, 180, default_refresh, 5)

st.sidebar.divider()
st.sidebar.subheader("Strategy: Trend + Pullback")
atr_filter = st.sidebar.slider("ATR% risk filter", 1.0, 6.0, 3.2, 0.1)
pullback_lookback = st.sidebar.slider("Pullback lookback (bars)", 10, 120, 30, 5)

st.sidebar.divider()
st.sidebar.subheader("Risk Plan (Stock)")
acct_size = st.sidebar.number_input("Account size ($)", min_value=0.0, value=100000.0, step=5000.0)
risk_pct = st.sidebar.slider("Risk per trade (%)", 0.1, 3.0, 0.5, 0.1)
atr_stop_mult = st.sidebar.slider("Stop = Entry - ATR*k", 0.5, 5.0, 2.0, 0.1)
rr_target = st.sidebar.slider("Target R multiple", 1.0, 5.0, 2.0, 0.25)

st.sidebar.divider()
st.sidebar.subheader("Options Sentiment (Reference)")
atm_band_pct = st.sidebar.slider("ATM band ±%", 2, 15, 5, 1) / 100.0
opt_weight = st.sidebar.slider("Options weight in score", 0, 30, 15, 1)

st.sidebar.caption("Only stocks are traded; options are used as sentiment/positioning reference.")

if auto_refresh:
    st_autorefresh(interval=refresh_sec * 1000, key="refresh")

TF_CONFIG = {
    "1D": {"period": "7d", "interval": "5m"},
    "1W": {"period": "3mo", "interval": "60m"},
    "1M": {"period": "1y", "interval": "1d"},
}

RISK_THRESHOLDS = {
    "1D": (3.5, 4.5),
    "1W": (3.0, 4.0),
    "1M": (2.2, 3.0),
}

def risk_label(atr_pct: float, tf_key: str) -> str:
    if atr_pct is None or (isinstance(atr_pct, float) and np.isnan(atr_pct)):
        return "N/A"
    ok_max, elev_max = RISK_THRESHOLDS.get(tf_key, (3.2, 4.0))
    if atr_pct <= ok_max:
        return "OK"
    elif atr_pct <= elev_max:
        return "Elevated"
    else:
        return "High"

@st.cache_data(ttl=20)
def fetch_price(sym: str, period: str, interval: str) -> pd.DataFrame:
    t = yf.Ticker(sym)
    df = t.history(period=period, interval=interval, auto_adjust=False)
    if df is None or df.empty:
        return pd.DataFrame()
    df = df.copy()
    df.index.name = "Time"
    return df

def plot_price(df: pd.DataFrame, title: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=df.index,
        open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
        name="Price"
    ))
    for k in ["EMA9", "EMA21", "EMA50", "VWAP"]:
        if k in df.columns:
            fig.add_trace(go.Scatter(x=df.index, y=df[k], name=k, mode="lines"))

    buys = df[df.get("BUY", False) == True]
    sells = df[df.get("SELL", False) == True]
    if not buys.empty:
        fig.add_trace(go.Scatter(
            x=buys.index, y=buys["Close"], mode="markers", name="BUY",
            marker=dict(symbol="triangle-up", size=12)
        ))
    if not sells.empty:
        fig.add_trace(go.Scatter(
            x=sells.index, y=sells["Close"], mode="markers", name="SELL",
            marker=dict(symbol="triangle-down", size=12)
        ))

    fig.update_layout(
        height=620,
        xaxis_rangeslider_visible=False,
        legend_orientation="h",
        margin=dict(l=10, r=10, t=50, b=10),
        title=title
    )
    return fig

def metric_row(col, label, value):
    col.metric(label, value if value is not None else "N/A")

symbols = [s.strip() for s in symbols_raw.split(",") if s.strip()]
if not symbols:
    st.error("Please input at least one symbol (e.g., TSLA).")
    st.stop()

cfg = TF_CONFIG[tf]
period, interval = cfg["period"], cfg["interval"]

st.title("Jane Quant — Trend + Pullback (Stocks)")

tab_single, tab_compare = st.tabs(["Single", "Compare"])

with tab_single:
    sym = symbols[0]
    df = fetch_price(sym, period=period, interval=interval)
    if df.empty:
        st.error(f"Could not fetch data for {sym}. Try another symbol/timeframe.")
        st.stop()

    df = prepare_features(df)
    df = generate_trend_pullback_signals(
        df,
        atr_pct_filter=atr_filter,
        pullback_lookback=pullback_lookback,
    )

    spot = float(df["Close"].iloc[-1])
    last = df.iloc[-1]

    atrp = None if np.isnan(last.get("ATR_PCT", np.nan)) else float(last["ATR_PCT"])
    rl = risk_label(atrp, tf)

    opt = fetch_options_metrics(sym, spot, atm_band_pct)
    opt_notes = interpret_options_sentiment(opt.get("pcr"), opt.get("iv_skew")) if opt.get("ok") else []

    score, score_detail = compute_trade_score(df, opt, opt_weight=opt_weight)

    risk_plan = compute_risk_plan(
        entry=spot,
        atr=float(last.get("ATR14", np.nan)),
        account_size=acct_size,
        risk_pct=risk_pct / 100.0,
        atr_stop_mult=atr_stop_mult,
        rr_target=rr_target,
    )

    c1, c2 = st.columns([2.2, 1.0], gap="large")
    with c1:
        st.plotly_chart(plot_price(df, f"{sym} — {tf} ({period}/{interval})"), use_container_width=True)

        st.subheader("Latest Metrics")
        mcols = st.columns(5)
        metric_row(mcols[0], "Last", f"{spot:.2f}")
        metric_row(mcols[1], "RSI14", None if np.isnan(last.get("RSI14", np.nan)) else f"{last['RSI14']:.1f}")
        metric_row(mcols[2], "ATR%", "N/A" if atrp is None else f"{atrp:.2f}%")
        metric_row(mcols[3], "Risk", rl)
        metric_row(mcols[4], "Trend", "Up" if bool(last.get("uptrend", False)) else "Down/Neutral")

    with c2:
        st.subheader("Trade Score (0–100)")
        st.progress(int(score))
        st.metric("Score", f"{score:.0f}/100")

        if bool(last.get("BUY", False)):
            st.success("✅ BUY signal (Trend + Pullback trigger)")
        elif bool(last.get("SELL", False)):
            st.warning("⚠️ SELL / Reduce signal")
        else:
            st.info("— No new trigger (watch)")

        st.caption("Score is a confidence gauge, not an auto-trade command.")

        st.divider()
        st.subheader("Why this score?")
        for r in summarize_score_reasons(score_detail):
            st.write("• " + r)

        st.divider()
        st.subheader("Risk Plan (Stock)")

        if atrp is not None:
            if rl == "High":
                st.error(f"Risk: {rl} — 波动偏大，短线信号更容易失真/扫损。")
            elif rl == "Elevated":
                st.warning(f"Risk: {rl} — 注意仓位/止损，减少追价。")
            else:
                st.success(f"Risk: {rl} — 波动环境相对健康。")

        if risk_plan["ok"]:
            st.write(f"• Suggested stop: **{risk_plan['stop']:.2f}**")
            st.write(f"• Suggested target: **{risk_plan['target']:.2f}**")
            st.write(f"• Risk per share: **{risk_plan['risk_per_share']:.2f}**")
            st.write(f"• Position size: **{risk_plan['shares']} shares**")
            st.write(f"• Est. $ risk: **{risk_plan['dollar_risk']:.0f}** (<= {risk_pct:.1f}% of account)")
        else:
            st.warning(risk_plan["msg"])

        st.divider()
        st.subheader("Options Sentiment (Reference)")
        if opt.get("ok"):
            st.write(f"Nearest expiry: **{opt['expiry']}**")
            st.metric("PCR (put vol / call vol)", "N/A" if np.isnan(opt["pcr"]) else f"{opt['pcr']:.2f}")
            st.metric("IV Skew (put IV - call IV)", "N/A" if np.isnan(opt["iv_skew"]) else f"{opt['iv_skew']:.3f}")
            for n in opt_notes:
                st.write("• " + n)
        else:
            st.write(opt.get("msg", "Options data unavailable."))

with tab_compare:
    st.subheader("Multi-symbol Compare (Score & Trend & Risk)")
    rows = []
    for sym in symbols[:12]:
        d = fetch_price(sym, period=period, interval=interval)
        if d.empty:
            rows.append({"Symbol": sym, "Score": np.nan, "Signal": "No data", "Trend": "", "ATR%": np.nan, "Risk": ""})
            continue

        d = prepare_features(d)
        d = generate_trend_pullback_signals(d, atr_pct_filter=atr_filter, pullback_lookback=pullback_lookback)
        spot = float(d["Close"].iloc[-1])
        last = d.iloc[-1]

        opt = fetch_options_metrics(sym, spot, atm_band_pct)
        score, _detail = compute_trade_score(d, opt, opt_weight=opt_weight)

        if bool(last.get("BUY", False)):
            sig = "BUY"
        elif bool(last.get("SELL", False)):
            sig = "SELL"
        else:
            sig = "WATCH"

        atrp2 = float(last.get("ATR_PCT", np.nan))
        rl2 = risk_label(atrp2, tf)

        rows.append({
            "Symbol": sym,
            "Score": float(score),
            "Signal": sig,
            "Trend": "Up" if bool(last.get("uptrend", False)) else "Down/Neutral",
            "ATR%": float(atrp2),
            "Risk": rl2,
        })

    table = pd.DataFrame(rows).sort_values(by="Score", ascending=False, na_position="last").reset_index(drop=True)
    st.dataframe(table, use_container_width=True)

st.sidebar.divider()
st.sidebar.caption(
    "Share link example:\n"
    f"?symbols=TSLA,NVDA,SPY&tf={tf}&refresh={refresh_sec}"
)
