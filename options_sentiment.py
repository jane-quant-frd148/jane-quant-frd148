import numpy as np
import pandas as pd
import yfinance as yf

def fetch_options_metrics(sym: str, spot: float, band_pct: float):
    try:
        t = yf.Ticker(sym)
        expiries = list(t.options or [])
        if not expiries:
            return {"ok": False, "msg": "No options expiries from data source."}

        expiry = expiries[0]
        chain = t.option_chain(expiry)
        calls = chain.calls.copy()
        puts = chain.puts.copy()

        for df in (calls, puts):
            for col in ("strike", "impliedVolatility", "volume", "openInterest"):
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="coerce")

        lo, hi = spot * (1 - band_pct), spot * (1 + band_pct)
        cb = calls[(calls["strike"] >= lo) & (calls["strike"] <= hi)]
        pb = puts[(puts["strike"] >= lo) & (puts["strike"] <= hi)]

        call_vol = float(cb["volume"].fillna(0).sum()) if not cb.empty else 0.0
        put_vol = float(pb["volume"].fillna(0).sum()) if not pb.empty else 0.0
        pcr = (put_vol / call_vol) if call_vol > 0 else np.nan

        call_iv = float(cb["impliedVolatility"].dropna().mean()) if not cb.empty else np.nan
        put_iv = float(pb["impliedVolatility"].dropna().mean()) if not pb.empty else np.nan
        iv_skew = (put_iv - call_iv) if (not np.isnan(call_iv) and not np.isnan(put_iv)) else np.nan

        return {
            "ok": True,
            "expiry": expiry,
            "pcr": pcr,
            "iv_skew": iv_skew,
            "call_vol": call_vol,
            "put_vol": put_vol,
            "band_pct": band_pct
        }
    except Exception as e:
        return {"ok": False, "msg": f"Options fetch error: {e}"}
