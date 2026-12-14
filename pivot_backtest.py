"""
Pivot-point ATM option buying backtest (NIFTY, 1-min data).

Rules (from note.py):
  - Classic floor pivots P, R1-R3, S1-S3 from previous day's spot H/L/C.
  - At 09:30, drop any level within 100 pts of spot.
  - From 09:30 on: spot rises into a level above -> buy ATM CE;
                   spot falls into a level below -> buy ATM PE.
  - Nearest expiry, marketable limit = premium + 30 (assumed filled at once).
  - SL = entry - 30. Once premium is +30, trail SL 30 below highest premium.
  - Exit on stop or at 15:15. One trade a day.

Execution assumptions:
  - Bars are labelled by their start time (09:15 = first bar).
  - Level touch is detected on a spot bar's high/low; entry is at the NEXT
    bar's option open (no look-ahead). Strike = spot at signal rounded to 50.
  - Stop is checked before updating the highest premium within a bar
    (conservative). Gap through the stop exits at that bar's open.
  - Time exit at the 15:15 bar open.

Usage: python3 pivot_backtest.py 2026-11-16 [nifty|banknifty] [atr]
  atr: stop = 5-min ATR(14) of the traded option at entry (instead of fixed 30 pts);
       the same ATR is the trail trigger and the trail distance.
"""
import os
import sys
import glob
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
LEVEL_BUFFER = 100
SL_PTS = 30
TRAIL_PTS = 30
LIMIT_PAD = 30
STRIKE_STEP = 50
LOT_SIZE = 65  # NIFTY lot size (2026); change if backtesting older dates
INDEX_NAME = "NIFTY"
STOP_MODE = "fixed"   # "fixed" (SL_PTS / TRAIL_PTS), "atr", or "step"
# "step": SL_PTS stop; once premium is up STEP_TRIGGER, stop moves ONCE to entry + STEP_LOCK,
#         then no more trailing (exit on that stop or at 15:15)
STEP_TRIGGER = 40
STEP_LOCK = 10
ATR_TF = "5min"
ATR_PERIOD = 14
ATR_MULT = 1.0
ATR_MIN_BARS = 3      # need at least this many completed 5-min bars before entry
HERE = os.path.dirname(os.path.abspath(__file__))
# per index: data folder, strike step, lot size (2026)
INDEX = {
    "nifty": ("NIFTY", os.path.join(HERE, "data"), 50, 65),
    "banknifty": ("BANKNIFTY", os.path.join(HERE, "data_banknifty"), 100, 30),
}


def expiry_folders():
    return sorted(os.path.basename(p.rstrip("/")) for p in glob.glob(DATA + "/20*/"))


def load_spot_day(day):
    """Spot bars for a date, from the folder that contains it."""
    for e in expiry_folders():
        if e >= day:
            s = pd.read_parquet(os.path.join(DATA, e, "spot_1min.parquet"))
            d = s[s.index.strftime("%Y-%m-%d") == day]
            if len(d):
                return d
    return None


def prev_trading_day(day):
    days = set()
    for e in expiry_folders():
        if e < day:
            continue
        s = pd.read_parquet(os.path.join(DATA, e, "spot_1min.parquet"))
        days.update(s.index.strftime("%Y-%m-%d"))
        break
    # also look one folder back for the start of a week
    fs = expiry_folders()
    i = next(i for i, e in enumerate(fs) if e >= day)
    if i > 0:
        s = pd.read_parquet(os.path.join(DATA, fs[i - 1], "spot_1min.parquet"))
        days.update(s.index.strftime("%Y-%m-%d"))
    prev = sorted(d for d in days if d < day)
    # skip special/short sessions (e.g. Muhurat ~60 bars) - not a real prior day
    for d in reversed(prev):
        if len(load_spot_day(d)) >= 300:
            return d
    raise ValueError(f"no full previous session found for {day}")


def pivots(h, l, c):
    p = (h + l + c) / 3
    return {
        "R3": h + 2 * (p - l), "R2": p + (h - l), "R1": 2 * p - l,
        "P": p,
        "S1": 2 * p - h, "S2": p - (h - l), "S3": l - 2 * (h - p),
    }


def run(day):
    expiry = next(e for e in expiry_folders() if e >= day)  # nearest expiry
    spot = load_spot_day(day)
    if spot is None:
        raise ValueError(f"{day} is not a trading day in the data")
    prev = load_spot_day(prev_trading_day(day))
    allopts = pd.read_parquet(os.path.join(DATA, expiry, "options_1min.parquet"))
    dstr = allopts.timestamp.dt.strftime("%Y-%m-%d")
    opts = allopts[dstr == day]
    prev_day = prev.index[0].strftime("%Y-%m-%d")
    opts_prev = allopts[dstr == prev_day]
    return simulate(day, expiry, spot, prev, opts, opts_prev if len(opts_prev) else None)


def option_atr(bars, entry_ts):
    """5-min ATR (Wilder, ATR_PERIOD) of an option from 1-min bars, using only 5-min bars
    that were COMPLETE before entry_ts. Returns (atr, n_5min_bars, 5-min frame)."""
    b = bars[bars.index < entry_ts]
    if b.empty:
        return float("nan"), 0, None
    r = b.resample(ATR_TF, label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    r = r[r.index + pd.Timedelta(ATR_TF) <= entry_ts]  # drop the still-forming bar
    if len(r) < ATR_MIN_BARS:
        return float("nan"), len(r), r
    pc = r.close.shift()
    tr = pd.concat([r.high - r.low, (r.high - pc).abs(), (r.low - pc).abs()], axis=1).max(axis=1)
    r["atr"] = tr.ewm(alpha=1 / ATR_PERIOD, adjust=False).mean()
    return float(r.atr.iloc[-1]), len(r), r


def simulate(day, expiry, spot, prev, opts, opts_prev=None):
    """Strategy for one day. spot/prev = that day's / previous session's spot bars,
    opts = that day's option bars for the nearest expiry,
    opts_prev = previous session's option bars of the same expiry (ATR warm-up), optional."""
    H, L, C = prev.high.max(), prev.low.min(), prev.close.iloc[-1]
    lv = pivots(H, L, C)

    t930 = pd.Timestamp(f"{day} 09:30")
    if t930 not in spot.index:
        raise ValueError(f"{day}: no 09:30 spot bar")
    spot930 = spot.loc[t930, "open"]
    active = {k: v for k, v in lv.items() if abs(v - spot930) > LEVEL_BUFFER}
    above = {k: v for k, v in active.items() if v > spot930}
    below = {k: v for k, v in active.items() if v < spot930}

    res = dict(day=day, expiry=expiry, prev_hlc=(H, L, C), levels=lv,
               spot930=spot930, active=active, trade=None)

    # --- signal ---
    signal = None
    scan = spot[(spot.index >= t930) & (spot.index < pd.Timestamp(f"{day} 15:15"))]
    for ts, b in scan.iterrows():
        up = [(k, v) for k, v in above.items() if b.high >= v]
        dn = [(k, v) for k, v in below.items() if b.low <= v]
        if up and dn:  # both in one bar: take the one nearer the bar open
            up_d = min(v for _, v in up) - b.open
            dn_d = b.open - max(v for _, v in dn)
            up, dn = (up, []) if up_d <= dn_d else ([], dn)
        if up:
            k, v = min(up, key=lambda x: x[1])
            signal = (ts, "CE", k, v, b.close)
            break
        if dn:
            k, v = max(dn, key=lambda x: x[1])
            signal = (ts, "PE", k, v, b.close)
            break
    if signal is None:
        return res

    sig_ts, otype, lvl_name, lvl, spot_sig = signal
    strike = int(round(spot_sig / STRIKE_STEP) * STRIKE_STEP)
    o = opts[(opts.strike == strike) & (opts.option_type == otype)].set_index("timestamp").sort_index()
    o = o[o.index <= pd.Timestamp(f"{day} 15:15")]
    after = o[o.index > sig_ts]
    if after.empty:
        res["skipped"] = (f"ATM {strike} {otype} not in data for {expiry} expiry "
                          f"(stored strikes {opts.strike.min()}-{opts.strike.max()})")
        return res
    entry_ts = after.index[0]
    entry = after.open.iloc[0]
    limit = entry + LIMIT_PAD  # marketable limit: fills at prevailing price

    atr = atr_n = atr_df = None
    if STOP_MODE == "atr":
        hist = o
        if opts_prev is not None:
            hp = opts_prev[(opts_prev.strike == strike) & (opts_prev.option_type == otype)]
            hist = pd.concat([hp.set_index("timestamp").sort_index(), o])
        atr, atr_n, atr_df = option_atr(hist[["open", "high", "low", "close"]], entry_ts)
        if not atr == atr:  # NaN
            res["skipped"] = f"not enough option bars for ATR ({atr_n} x {ATR_TF})"
            return res
        sl_pts = trail_pts = ATR_MULT * atr
    else:
        sl_pts, trail_pts = SL_PTS, (STEP_TRIGGER if STOP_MODE == "step" else TRAIL_PTS)

    stop, high_px = entry - sl_pts, entry
    init_stop = stop
    trail_ts = None
    trail_on = False
    exit_ts = exit_px = reason = None
    stops = []
    for ts, b in after.iterrows():
        if ts == pd.Timestamp(f"{day} 15:15"):
            exit_ts, exit_px, reason = ts, b.open, "time 15:15"
            break
        if b.low <= stop:  # stop checked with the stop level from previous bars
            exit_ts, exit_px = ts, min(stop, b.open)
            reason = ("locked stop" if STOP_MODE == "step" else "trailing stop") if trail_on else "stop loss"
            stops.append((ts, stop))
            break
        high_px = max(high_px, b.high)
        if STOP_MODE == "step":
            if not trail_on and high_px - entry >= STEP_TRIGGER:  # one move, then stop is fixed
                trail_ts, trail_on = ts, True
                stop = max(stop, entry + STEP_LOCK)
        elif high_px - entry >= trail_pts:
            if not trail_on:
                trail_ts = ts
            trail_on = True
            stop = max(stop, high_px - trail_pts)
        stops.append((ts, stop))
    if exit_ts is None:  # data ended before 15:15
        exit_ts, exit_px, reason = after.index[-1], after.close.iloc[-1], "last bar"

    pnl = exit_px - entry
    res["trade"] = dict(signal_ts=sig_ts, side=otype, level=lvl_name, level_px=lvl,
                        spot_at_signal=spot_sig, strike=strike, symbol=o.symbol.iloc[0],
                        entry_ts=entry_ts, entry=entry, limit=limit,
                        max_premium=high_px, exit_ts=exit_ts, exit=exit_px, reason=reason,
                        pnl_pts=pnl, pnl_rs=pnl * LOT_SIZE,
                        stop_mode=STOP_MODE, sl_pts=sl_pts, trail_pts=trail_pts, init_stop=init_stop,
                        trail_ts=trail_ts, atr=atr, atr_bars=atr_n)
    res["_plot"] = (spot, o, stops)
    res["_atr"] = atr_df
    return res


UP, DN = "#26a69a", "#ef5350"
LEVEL_COL = {"P": "#1565c0", "R": "#c62828", "S": "#2e7d32"}


def candle_trace(df, name):
    return go.Candlestick(x=df.index, open=df.open, high=df.high, low=df.low, close=df.close,
                          name=name, increasing_line_color=UP, decreasing_line_color=DN,
                          increasing_fillcolor=UP, decreasing_fillcolor=DN, line_width=1)


def plot(res, path):
    """Interactive Plotly chart: NIFTY candles + pivots + entry/exit, and the traded option."""
    day = res["day"]
    t = res["trade"]
    if t:
        spot, o, stops = res["_plot"]
    else:
        spot, o, stops = load_spot_day(day), None, []

    atr_df = res.get("_atr")
    show_atr = bool(t) and atr_df is not None and "atr" in atr_df
    rows = (3 if show_atr else 2) if t else 1
    titles = [f"{INDEX_NAME} spot {day}  |  prev H/L/C {res['prev_hlc'][0]:.1f}/{res['prev_hlc'][1]:.1f}/"
              f"{res['prev_hlc'][2]:.1f}  |  09:30 spot {res['spot930']:.1f} "
              f"(shaded = ±{LEVEL_BUFFER} ignore zone)"]
    if t:
        titles.append(f"{t['symbol']}  |  entry {t['entry']:.2f} → exit {t['exit']:.2f} ({t['reason']})  |  "
                      f"P&L {t['pnl_pts']:+.2f} pts  (₹{t['pnl_rs']:+,.0f} / lot of {LOT_SIZE})")
    if show_atr:
        titles.append(f"{t['symbol']} 5-min ATR({ATR_PERIOD}) – value at entry used as stop / trail distance")
    heights = {1: [1.0], 2: [0.6, 0.4], 3: [0.5, 0.35, 0.15]}[rows]
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                        row_heights=heights, subplot_titles=titles)

    # ---- row 1: index spot ----
    fig.add_trace(candle_trace(spot, INDEX_NAME), row=1, col=1)
    x0, x1 = spot.index[0], spot.index[-1]
    for k, v in res["levels"].items():
        act = k in res["active"]
        c = LEVEL_COL[k[0]]
        fig.add_trace(go.Scatter(
            x=[x0, x1], y=[v, v], mode="lines", name=f"{k} {v:.1f}" + ("" if act else " (ignored)"),
            line=dict(color=c, width=1.4 if act else 1, dash="solid" if act else "dot"),
            opacity=1 if act else 0.5,
            hovertemplate=f"{k}: {v:.2f}<extra></extra>"), row=1, col=1)
        fig.add_annotation(x=x1, y=v, text=f"{k} {v:.1f}" + ("" if act else " (ign)"), showarrow=False,
                           xanchor="left", font=dict(size=10, color=c), row=1, col=1)
    fig.add_hrect(y0=res["spot930"] - LEVEL_BUFFER, y1=res["spot930"] + LEVEL_BUFFER,
                  fillcolor="grey", opacity=0.08, line_width=0, row=1, col=1)
    fig.add_vline(x=pd.Timestamp(f"{day} 09:30"), line=dict(color="grey", dash="dash", width=1))

    vals = list(res["active"].values())
    lo = min([spot.low.min()] + vals)
    hi = max([spot.high.max()] + vals)
    pad = (hi - lo) * 0.05
    fig.update_yaxes(range=[lo - pad, hi + pad], title_text="Spot", row=1, col=1)

    if t:
        # spot price at the moments we bought / sold the option
        spot_entry = spot.open.asof(t["entry_ts"])
        spot_exit = spot.open.asof(t["exit_ts"])
        sym = "triangle-up" if t["side"] == "CE" else "triangle-down"
        fig.add_trace(go.Scatter(
            x=[t["signal_ts"]], y=[t["level_px"]], mode="markers", name=f"signal: {t['level']} touched",
            marker=dict(symbol=sym, size=14, color="orange", line=dict(color="black", width=1)),
            hovertemplate=f"Signal {t['level']} {t['level_px']:.2f}<br>%{{x|%H:%M}}<extra></extra>"),
            row=1, col=1)
        fig.add_trace(go.Scatter(
            x=[t["entry_ts"]], y=[spot_entry], mode="markers+text", name=f"BUY {t['strike']} {t['side']}",
            text=[f"BUY {t['strike']} {t['side']} @ {t['entry']:.2f}"], textposition="top center",
            textfont=dict(color="green", size=11),
            marker=dict(symbol="triangle-up", size=14, color="green", line=dict(color="black", width=1)),
            hovertemplate=(f"BUY {t['symbol']}<br>premium {t['entry']:.2f}<br>"
                           f"spot {spot_entry:.2f}<br>%{{x|%H:%M}}<extra></extra>")), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=[t["exit_ts"]], y=[spot_exit], mode="markers+text", name="EXIT",
            text=[f"EXIT @ {t['exit']:.2f}"], textposition="bottom center",
            textfont=dict(color="red", size=11),
            marker=dict(symbol="triangle-down", size=14, color="red", line=dict(color="black", width=1)),
            hovertemplate=(f"EXIT ({t['reason']})<br>premium {t['exit']:.2f}<br>"
                           f"spot {spot_exit:.2f}<br>%{{x|%H:%M}}<extra></extra>")), row=1, col=1)

        # ---- row 2: traded option ----
        fig.add_trace(candle_trace(o, t["symbol"]), row=2, col=1)
        st = pd.Series(dict(stops))
        fig.add_trace(go.Scatter(x=st.index, y=st.values, mode="lines", name="stop (trailing)",
                                 line=dict(color="purple", width=1.2, shape="hv")), row=2, col=1)
        fig.add_trace(go.Scatter(
            x=[t["entry_ts"]], y=[t["entry"]], mode="markers+text", name=f"entry {t['entry']:.2f}",
            text=[f"ENTRY {t['entry']:.2f}"], textposition="bottom center", textfont=dict(color="green"),
            marker=dict(symbol="triangle-up", size=15, color="green", line=dict(color="black", width=1)),
            hovertemplate=f"ENTRY {t['entry']:.2f}<br>%{{x|%H:%M}}<extra></extra>"), row=2, col=1)
        fig.add_trace(go.Scatter(
            x=[t["exit_ts"]], y=[t["exit"]], mode="markers+text", name=f"exit {t['exit']:.2f}",
            text=[f"EXIT {t['exit']:.2f}"], textposition="top center", textfont=dict(color="red"),
            marker=dict(symbol="triangle-down", size=15, color="red", line=dict(color="black", width=1)),
            hovertemplate=f"EXIT {t['exit']:.2f} ({t['reason']})<br>%{{x|%H:%M}}<extra></extra>"),
            row=2, col=1)
        for ts, c in ((t["entry_ts"], "green"), (t["exit_ts"], "red")):
            fig.add_vline(x=ts, line=dict(color=c, width=1), opacity=0.5)
        fig.update_yaxes(title_text="Premium", row=2, col=1)

        # initial stop, trail trigger level, highest premium while in the trade
        trig = t["entry"] + t["trail_pts"]
        for y, name, col, dash in ((t["init_stop"], f"initial SL {t['init_stop']:.2f}", "#c62828", "dash"),
                                   (trig, f"trail trigger {trig:.2f} (entry + {t['trail_pts']:.2f})", "#ef6c00", "dot")):
            fig.add_trace(go.Scatter(x=[t["entry_ts"], t["exit_ts"]], y=[y, y], mode="lines", name=name,
                                     line=dict(color=col, dash=dash, width=1.3),
                                     hovertemplate=name + "<extra></extra>"), row=2, col=1)
        live = o[(o.index >= t["entry_ts"]) & (o.index <= t["exit_ts"])]
        if len(live):
            hi_ts = live.high.idxmax()
            fig.add_trace(go.Scatter(
                x=[hi_ts], y=[live.high.max()], mode="markers+text", name=f"max premium {live.high.max():.2f}",
                text=[f"MAX {live.high.max():.2f}"], textposition="top center", textfont=dict(color="#6a1b9a"),
                marker=dict(symbol="star", size=12, color="#6a1b9a")), row=2, col=1)
        if t["trail_ts"] is not None:
            fig.add_trace(go.Scatter(
                x=[t["trail_ts"]], y=[trig], mode="markers", name=f"trailing ON {t['trail_ts']:%H:%M}",
                marker=dict(symbol="diamond", size=11, color="#ef6c00", line=dict(color="black", width=1))),
                row=2, col=1)

        info = [f"<b>{day}  {t['symbol']}</b>",
                f"Signal {t['signal_ts']:%H:%M}: spot touched {t['level']} {t['level_px']:.2f} "
                f"→ buy {t['side']} (spot {t['spot_at_signal']:.2f}, ATM {t['strike']})",
                f"Entry {t['entry_ts']:%H:%M} @ {t['entry']:.2f}  (limit {t['limit']:.2f})",
                (f"Stop = 5-min ATR({ATR_PERIOD}) = {t['sl_pts']:.2f} pts "
                 f"({t['atr_bars']} completed 5-min bars)" if t["stop_mode"] == "atr"
                 else f"Stop = fixed {t['sl_pts']:.0f} pts"),
                (f"Initial SL {t['init_stop']:.2f} · at {trig:.2f} (+{STEP_TRIGGER}) stop moves once to "
                 f"{t['entry'] + STEP_LOCK:.2f} (entry+{STEP_LOCK}), no further trailing"
                 if t["stop_mode"] == "step" else
                 f"Initial SL {t['init_stop']:.2f} · trail trigger {trig:.2f} · trail {t['trail_pts']:.2f} below high"),
                (f"Stop moved: {t['trail_ts']:%H:%M}" if t["stop_mode"] == "step" else
                 f"Trailing ON: {t['trail_ts']:%H:%M}") if t["trail_ts"] is not None
                else "Stop never moved" if t["stop_mode"] == "step" else "Trailing never activated",
                f"Max premium {t['max_premium']:.2f}",
                f"Exit {t['exit_ts']:%H:%M} @ {t['exit']:.2f} ({t['reason']})",
                f"<b>P&L {t['pnl_pts']:+.2f} pts = ₹{t['pnl_rs']:+,.0f} / lot of {LOT_SIZE}</b> (before costs)"]
        fig.add_annotation(text="<br>".join(info), xref="paper", yref="paper", x=0.005, y=0.995,
                           xanchor="left", yanchor="top", showarrow=False, align="left",
                           font=dict(size=11), bgcolor="rgba(255,255,255,0.88)",
                           bordercolor="#999", borderwidth=1)

        if show_atr:
            fig.add_trace(go.Scatter(x=atr_df.index, y=atr_df.atr, mode="lines", name="5-min ATR",
                                     line=dict(color="#455a64", width=1.4, shape="hv")), row=3, col=1)
            fig.add_trace(go.Scatter(
                x=[atr_df.index[-1]], y=[t["sl_pts"]], mode="markers+text", name=f"ATR used {t['sl_pts']:.2f}",
                text=[f"ATR used {t['sl_pts']:.2f}"], textposition="top left",
                marker=dict(size=10, color="#c62828")), row=3, col=1)
            fig.update_yaxes(title_text="ATR", row=3, col=1)

    fig.update_xaxes(rangeslider_visible=False, tickformat="%H:%M", range=[x0, x1])
    fig.update_layout(template="plotly_white", height=(1150 if rows == 3 else 950) if t else 600,
                      hovermode="x unified",
                      margin=dict(l=60, r=110, t=60, b=140),
                      # anchor the legend's TOP below the x-axis so it grows downward,
                      # not up over the option chart
                      legend=dict(orientation="h", yanchor="top", y=-0.04, x=0))
    if t:  # premium axis fits the option's full range (and the stop) with some padding
        lo, hi = min(o.low.min(), t["init_stop"]), max(o.high.max(), t["entry"] + t["trail_pts"])
        pad = (hi - lo) * 0.05
        fig.update_yaxes(range=[lo - pad, hi + pad], row=2, col=1)
    fig.write_html(path, include_plotlyjs="cdn")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a.lower() not in ("atr", "step")]
    for a in sys.argv[1:]:
        if a.lower() in ("atr", "step"):
            STOP_MODE = a.lower()
    day = args[0] if len(args) > 0 else "2026-11-16"
    idx = args[1].lower() if len(args) > 1 else "nifty"
    INDEX_NAME, DATA, STRIKE_STEP, LOT_SIZE = INDEX[idx]
    print(f"Index {INDEX_NAME}")
    r = run(day)
    print(f"Day {day}  nearest expiry {r['expiry']}")
    print("Prev H/L/C: %.2f / %.2f / %.2f" % r["prev_hlc"])
    print("Levels:", {k: round(float(v), 2) for k, v in r["levels"].items()})
    print(f"09:30 spot {r['spot930']:.2f}; active levels:", {k: round(float(v), 2) for k, v in r["active"].items()})
    if r["trade"]:
        for k, v in r["trade"].items():
            print(f"  {k}: {round(float(v), 2) if isinstance(v, float) else v}")
    else:
        print("No trade:", r.get("skipped", "spot never reached an active level."))
    os.makedirs("output", exist_ok=True)
    out = os.path.join("output", f"pivot_backtest_{'' if idx == 'nifty' else idx + '_'}{day}"
                       f"{'' if STOP_MODE == 'fixed' else '_' + STOP_MODE}.html")
    plot(r, out)
    print("Plot:", out)
