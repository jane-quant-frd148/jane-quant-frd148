import numpy as np
import pandas as pd

def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()

def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    close = df["Close"].astype(float)
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()

def vwap(df: pd.DataFrame) -> pd.Series:
    price = (df["High"] + df["Low"] + df["Close"]) / 3.0
    vol = df["Volume"].replace(0, np.nan)
    pv = price * vol
    return pv.cumsum() / vol.cumsum()

def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["EMA9"] = ema(out["Close"], 9)
    out["EMA21"] = ema(out["Close"], 21)
    out["EMA50"] = ema(out["Close"], 50)
    out["RSI14"] = rsi(out["Close"], 14)
    out["ATR14"] = atr(out, 14)
    out["ATR_PCT"] = (out["ATR14"] / out["Close"]) * 100.0
    out["VWAP"] = vwap(out)
    return out

def generate_trend_pullback_signals(
    df: pd.DataFrame,
    atr_pct_filter: float = 3.2,
    pullback_lookback: int = 30,
) -> pd.DataFrame:
    out = df.copy()

    out["uptrend"] = out["EMA21"] > out["EMA50"]

    out["pullback_zone"] = (
        (out["Close"] <= out["EMA21"] + 0.30 * out["ATR14"])
        | (out["Close"] <= out["VWAP"] + 0.30 * out["ATR14"])
    )

    out["ema_fast_above"] = out["EMA9"] > out["EMA21"]
    out["ema_cross_up"] = out["ema_fast_above"] & (~out["ema_fast_above"].shift(1).fillna(False))

    out["reclaim_vwap"] = (out["Close"] > out["VWAP"]) & (out["Close"].shift(1) <= out["VWAP"].shift(1))

    out["risk_ok"] = out["ATR_PCT"] < float(atr_pct_filter)

    out["had_pullback_recently"] = (
        out["pullback_zone"].rolling(int(pullback_lookback)).max().fillna(False).astype(bool)
    )

    out["BUY"] = (
        out["uptrend"]
        & out["had_pullback_recently"]
        & (out["ema_cross_up"] | out["reclaim_vwap"])
        & (out["RSI14"] < 72)
        & out["risk_ok"]
    )

    out["trend_break"] = out["EMA21"] < out["EMA50"]
    out["weak_below_vwap"] = (out["Close"] < out["VWAP"]) & (out["EMA9"] < out["EMA21"])

    out["SELL"] = (
        (out["trend_break"] | out["weak_below_vwap"])
        | ((out["RSI14"] > 75) & (out["Close"] < out["VWAP"]))
    ) & (out["ATR_PCT"] < (float(atr_pct_filter) + 0.8))

    return out
