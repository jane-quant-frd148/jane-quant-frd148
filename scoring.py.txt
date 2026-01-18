import math
import numpy as np

def interpret_options_sentiment(pcr: float, iv_skew: float):
    notes = []
    if pcr is None or (isinstance(pcr, float) and np.isnan(pcr)):
        notes.append("PCR: insufficient/illiquid data")
    else:
        if pcr > 1.2:
            notes.append(f"PCR={pcr:.2f}: puts heavier near ATM (defensive / bearish tone)")
        elif pcr < 0.8:
            notes.append(f"PCR={pcr:.2f}: calls heavier near ATM (aggressive / bullish tone)")
        else:
            notes.append(f"PCR={pcr:.2f}: neutral-ish flow")

    if iv_skew is None or (isinstance(iv_skew, float) and np.isnan(iv_skew)):
        notes.append("IV skew: insufficient data")
    else:
        if iv_skew > 0.03:
            notes.append(f"IV skew={iv_skew:.3f}: puts pricier (downside hedge demand)")
        elif iv_skew < -0.03:
            notes.append(f"IV skew={iv_skew:.3f}: calls pricier (upside demand)")
        else:
            notes.append(f"IV skew={iv_skew:.3f}: neutral-ish")
    return notes

def _clip(x, lo, hi):
    return max(lo, min(hi, x))

def compute_trade_score(df, opt: dict, opt_weight: int = 15):
    last = df.iloc[-1]
    detail = {"components": [], "adjustments": []}

    trend = 0
    if bool(last.get("uptrend", False)):
        trend += 22
        detail["components"].append(("Uptrend (EMA21>EMA50)", 22))
    else:
        trend += 6
        detail["components"].append(("Not uptrend", 6))

    try:
        e21 = float(last.get("EMA21", np.nan))
        e50 = float(last.get("EMA50", np.nan))
        px = float(last.get("Close", np.nan))
        if not np.isnan(e21) and not np.isnan(e50) and not np.isnan(px) and px > 0:
            gap = (e21 - e50) / px
            bonus = _clip(gap * 200, 0, 18)
            trend += bonus
            detail["components"].append(("Trend strength (EMA gap)", float(bonus)))
    except Exception:
        pass
    trend = _clip(trend, 0, 40)

    setup = 0
    if bool(last.get("had_pullback_recently", False)):
        setup += 12
        detail["components"].append(("Recent pullback zone", 12))
    if bool(last.get("reclaim_vwap", False)):
        setup += 8
        detail["components"].append(("Reclaim VWAP trigger", 8))
    if bool(last.get("ema_cross_up", False)):
        setup += 8
        detail["components"].append(("EMA9 cross up EMA21 trigger", 8))
    setup = _clip(setup, 0, 25)

    mom = 0
    rsi = float(last.get("RSI14", np.nan))
    if not np.isnan(rsi):
        if 40 <= rsi <= 65:
            mom = 15
            detail["components"].append(("RSI sweet spot (40-65)", 15))
        elif 30 <= rsi < 40:
            mom = 11
            detail["components"].append(("RSI low-ish (30-40)", 11))
        elif 65 < rsi <= 72:
            mom = 8
            detail["components"].append(("RSI warm (65-72)", 8))
        elif rsi > 72:
            mom = 3
            detail["components"].append(("RSI hot (>72)", 3))
        else:
            mom = 6
            detail["components"].append(("RSI very low (<30)", 6))
    else:
        mom = 7
        detail["components"].append(("RSI N/A", 7))

    risk = 20
    atr_pct = float(last.get("ATR_PCT", np.nan))
    if not np.isnan(atr_pct):
        penalty = _clip((atr_pct - 2.5) * 8, 0, 18)
        risk = 20 - penalty
        detail["components"].append(("ATR% risk", float(risk)))
    else:
        detail["components"].append(("ATR% N/A", float(risk)))

    base = _clip(trend + setup + mom + risk, 0, 100)

    adj = 0.0
    if opt and opt.get("ok") and opt_weight > 0:
        pcr = opt.get("pcr", np.nan)
        skew = opt.get("iv_skew", np.nan)

        if not (isinstance(pcr, float) and np.isnan(pcr)):
            if pcr > 1.2:
                adj -= opt_weight * 0.6
                detail["adjustments"].append(("Options: PCR bearish", -opt_weight * 0.6))
            elif pcr < 0.8:
                adj += opt_weight * 0.6
                detail["adjustments"].append(("Options: PCR bullish", opt_weight * 0.6))

        if not (isinstance(skew, float) and np.isnan(skew)):
            if skew > 0.03:
                adj -= opt_weight * 0.4
                detail["adjustments"].append(("Options: put skew", -opt_weight * 0.4))
            elif skew < -0.03:
                adj += opt_weight * 0.4
                detail["adjustments"].append(("Options: call skew", opt_weight * 0.4))

    score = _clip(base + adj, 0, 100)
    detail["base"] = float(base)
    detail["final"] = float(score)
    detail["opt_adj"] = float(adj)
    return float(score), detail

def summarize_score_reasons(detail: dict):
    if not detail:
        return ["No detail available."]
    lines = []
    comps = sorted(detail.get("components", []), key=lambda x: -float(x[1]))
    for name, val in comps[:6]:
        lines.append(f"{name}: +{float(val):.1f}")
    for name, val in detail.get("adjustments", [])[:3]:
        sign = "+" if val >= 0 else ""
        lines.append(f"{name}: {sign}{float(val):.1f}")
    lines.append(f"Base={detail.get('base', 0):.1f}, OptAdj={detail.get('opt_adj', 0):.1f}, Final={detail.get('final', 0):.1f}")
    return lines

def compute_risk_plan(entry: float, atr: float, account_size: float, risk_pct: float, atr_stop_mult: float, rr_target: float):
    if entry is None or entry <= 0:
        return {"ok": False, "msg": "Invalid entry price."}
    if atr is None or (isinstance(atr, float) and np.isnan(atr)) or atr <= 0:
        return {"ok": False, "msg": "ATR not available yet (need more bars)."}
    if account_size <= 0 or risk_pct <= 0:
        return {"ok": False, "msg": "Account size / risk% must be > 0."}

    stop = entry - float(atr_stop_mult) * atr
    risk_per_share = entry - stop
    if risk_per_share <= 0:
        return {"ok": False, "msg": "Computed risk/share invalid."}

    dollar_risk_allowed = account_size * risk_pct
    shares = int(math.floor(dollar_risk_allowed / risk_per_share))
    shares = max(shares, 0)

    target = entry + float(rr_target) * risk_per_share

    return {
        "ok": True,
        "stop": float(stop),
        "target": float(target),
        "risk_per_share": float(risk_per_share),
        "shares": int(shares),
        "dollar_risk": float(shares * risk_per_share),
    }
