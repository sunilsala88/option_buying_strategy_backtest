"""
Run the pivot strategy on every day in the data and report performance.

Usage: python backtest_all.py [nifty|banknifty] [capital] [alloc] [atr|step]
  step: SL 30 pts; at +40 the stop moves once to entry+10; no further trailing
  atr: stop / trail = 5-min ATR(14) of the traded option at entry, instead of fixed 30 pts
  alloc (e.g. 0.9): size each trade as floor(alloc * capital / (premium * lot)) lots
  (compounding). Omitted -> fixed 1 lot.

Assumptions:
  - Default 1 lot per trade (or alloc-based lots) at the CURRENT lot size (BANKNIFTY 30, NIFTY 65) for the whole
    history, so rupee P&L is in today's contract terms.
  - Trade fills as in pivot_backtest.simulate (next 1-min bar open, no extra slippage).
  - Costs per round trip at current Indian discount-broker rates (see costs()).
  - A day is SKIPPED (not traded, not counted) when its data is missing or incomplete:
      * the day's spot session is incomplete (< MIN_BARS bars, or not 09:15-15:28),
      * the previous trading day (per a calendar built from NIFTY + BANKNIFTY data,
        so a missing day is told apart from a holiday) is missing or incomplete,
      * no option data for the day, or the ATM strike isn't stored,
      * the traded option has gaps between entry and exit (> MAX_OPT_GAP missing minutes),
      * capital < 1 lot's premium.
  - Muhurat / weekend special sessions are not regular days: not traded, not used as "previous day".
"""
import os
import sys
import glob
import math
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import pivot_backtest as pb

MIN_BARS = 370      # of 375 one-minute bars 09:15-15:29
MAX_OPT_GAP = 5     # max missing 1-min bars for the traded option from entry to exit


def load_spot(folder):
    fs = sorted(glob.glob(os.path.join(folder, "20*", "spot_1min.parquet")))
    s = pd.concat(pd.read_parquet(f) for f in fs)
    return s[~s.index.duplicated(keep="last")].sort_index()


def is_special(day, bars):
    """Muhurat / weekend sessions - real sessions but not regular trading days."""
    return pd.Timestamp(day).weekday() >= 5 or bars.index[0].hour >= 12


def is_complete(bars):
    t = bars.index
    return (len(bars) >= MIN_BARS and t[0].strftime("%H:%M") <= "09:16"
            and t[-1].strftime("%H:%M") >= "15:28")


def option_gap(o, entry_ts, exit_ts):
    """Missing 1-min bars of the traded contract between entry and exit (inclusive)."""
    want = pd.date_range(entry_ts, exit_ts, freq="1min")
    return len(want.difference(o.index))


# NSE freeze quantity: bigger orders are split into slices, each paying brokerage
FREEZE_QTY = {"NIFTY": 1800, "BANKNIFTY": 900}


def costs(entry, exit_, qty, freeze=10**9):
    buy, sell = entry * qty, exit_ * qty
    orders = math.ceil(qty / freeze)
    brokerage = 20 * 2 * orders
    stt = 0.001 * sell                       # 0.1% on sell-side premium
    exch = 0.0003503 * (buy + sell)          # NSE option txn charge
    sebi = 10e-7 * (buy + sell)              # ₹10 / crore
    stamp = 0.00003 * buy                    # 0.003% on buy
    gst = 0.18 * (brokerage + exch + sebi)
    return brokerage + stt + exch + sebi + stamp + gst


def valid_days():
    """Yield (day, expiry, spot_bars, prev_bars, opts, opts_prev, None) for every regular day whose
    data is complete, or (day, ..., skip_reason) for days that must be skipped.
    Uses the index already set in pb (pb.DATA)."""
    folders = pb.expiry_folders()
    spot = load_spot(pb.DATA)
    by_day = {d.strftime("%Y-%m-%d"): g for d, g in spot.groupby(spot.index.normalize())}
    days = sorted(by_day)

    # trading calendar = regular sessions seen in EITHER index's data (holidays are shared)
    calendar = set()
    for folder in {pb.INDEX["nifty"][1], pb.INDEX["banknifty"][1]}:
        s = load_spot(folder)
        for d, g in s.groupby(s.index.normalize()):
            if not is_special(d, g):
                calendar.add(d.strftime("%Y-%m-%d"))
    calendar = sorted(calendar)
    cal_prev = {d: calendar[i - 1] for i, d in enumerate(calendar) if i > 0}

    def skip(day, why):
        return day, None, None, None, None, None, why

    fi = 0
    cur_folder, opts_by_day = None, {}
    for day in days:
        if is_special(day, by_day[day]):
            continue
        if not is_complete(by_day[day]):
            yield skip(day, f"incomplete spot session ({len(by_day[day])} bars)")
            continue
        prev = cal_prev.get(day)
        if prev is None:
            continue  # first day in the calendar
        if prev not in by_day:
            yield skip(day, "previous trading day missing from data")
            continue
        if not is_complete(by_day[prev]):
            yield skip(day, "previous trading day incomplete")
            continue
        # weekday gap the calendar itself can't explain (both datasets missing a day)
        if np.busday_count(prev, day) > 3:
            yield skip(day, "previous trading day missing from data")
            continue
        while fi < len(folders) and folders[fi] < day:
            fi += 1
        if fi == len(folders):
            return
        expiry = folders[fi]
        if expiry != cur_folder:
            o = pd.read_parquet(os.path.join(pb.DATA, expiry, "options_1min.parquet"),
                                columns=["timestamp", "open", "high", "low", "close", "symbol",
                                         "strike", "option_type"])
            opts_by_day = {d.strftime("%Y-%m-%d"): g for d, g in o.groupby(o.timestamp.dt.normalize())}
            cur_folder = expiry
            print(f"  {expiry}", flush=True)
        opts = opts_by_day.get(day)
        if opts is None:
            yield skip(day, "no option data for day")
            continue
        yield day, expiry, by_day[day], by_day[prev], opts, opts_by_day.get(prev), None


def main():
    args = [a for a in sys.argv[1:] if a.lower() not in ("atr", "step")]
    for a in sys.argv[1:]:
        if a.lower() in ("atr", "step"):
            pb.STOP_MODE = a.lower()
    idx = args[0].lower() if len(args) > 0 else "banknifty"
    capital0 = float(args[1]) if len(args) > 1 else 100_000
    pb.INDEX_NAME, pb.DATA, pb.STRIKE_STEP, pb.LOT_SIZE = pb.INDEX[idx]
    alloc = float(args[2]) if len(args) > 2 and float(args[2]) > 0 else None
    lot = pb.LOT_SIZE
    freeze = FREEZE_QTY[pb.INDEX_NAME]

    capital = capital0
    rows, skips = [], []
    for day, expiry, sp, pv, opts, opts_prev, why in valid_days():
        if why:
            skips.append((day, why))
            continue
        try:
            r = pb.simulate(day, expiry, sp, pv, opts, opts_prev)
        except ValueError as e:
            skips.append((day, str(e)))
            continue
        t = r["trade"]
        if t is None:
            if "skipped" in r:
                skips.append((day, r["skipped"]))
            rows.append(dict(day=day, traded=False, pnl=0.0, capital=capital))
            continue
        o = r["_plot"][1]
        gap = option_gap(o, t["entry_ts"], t["exit_ts"])
        if gap > MAX_OPT_GAP or t["reason"] == "last bar":
            skips.append((day, f"traded option data incomplete ({gap} bars missing)"))
            continue
        lots = int(alloc * capital // (t["entry"] * lot)) if alloc else 1
        if lots < 1 or t["entry"] * lot * lots > capital:
            skips.append((day, "insufficient capital"))
            rows.append(dict(day=day, traded=False, pnl=0.0, capital=capital))
            continue
        qty = lots * lot
        gross = t["pnl_pts"] * qty
        cost = costs(t["entry"], t["exit"], qty, freeze)
        net = gross - cost
        capital += net
        rows.append(dict(day=day, traded=True, expiry=expiry, side=t["side"], level=t["level"],
                         strike=t["strike"], entry_ts=t["entry_ts"], entry=t["entry"],
                         exit_ts=t["exit_ts"], exit=t["exit"], reason=t["reason"],
                         pnl_pts=t["pnl_pts"], gross=gross, cost=cost, pnl=net, capital=capital,
                         opt_missing_bars=gap, lots=lots, qty=qty, deployed=t["entry"] * qty,
                         capital_before=capital - net, sl_pts=t["sl_pts"], atr_bars=t["atr_bars"]))

    df = pd.DataFrame(rows)
    df["day"] = pd.to_datetime(df.day)
    tr = df[df.traded].copy()
    tag = (f"{idx}_alloc{round(alloc * 100)}" if alloc else idx) + ("" if pb.STOP_MODE == "fixed" else "_" + pb.STOP_MODE)
    size = f"{alloc:.0%} of capital per trade, lot {lot}" if alloc else f"1 lot = {lot}"
    size += {"atr": ", stop = 5-min ATR(14)",
             "step": f", SL {pb.SL_PTS} pts, +{pb.STEP_TRIGGER} → stop to entry+{pb.STEP_LOCK}, no trail"
             }.get(pb.STOP_MODE, f", stop = {pb.SL_PTS} pts")
    report(df, tr, skips, capital0, tag, size)


def streak(x):
    best = cur = 0
    for v in x:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def report(df, tr, skips, capital0, idx, size):
    eq = pd.concat([pd.Series([capital0], index=[df.day.iloc[0] - pd.Timedelta(days=1)]),
                    df.set_index("day").capital])
    dd = eq - eq.cummax()
    ddp = dd / eq.cummax()
    years = (df.day.iloc[-1] - df.day.iloc[0]).days / 365.25
    final = eq.iloc[-1]
    daily = eq.pct_change().dropna()
    wins, losses = tr[tr.pnl > 0], tr[tr.pnl <= 0]
    pf = wins.pnl.sum() / -losses.pnl.sum() if len(losses) and losses.pnl.sum() < 0 else math.inf
    cagr = (final / capital0) ** (1 / years) - 1 if final > 0 else -1
    sharpe = daily.mean() / daily.std() * np.sqrt(252) if daily.std() > 0 else 0
    downside = np.sqrt((daily.clip(upper=0) ** 2).mean())  # downside deviation over all days
    sortino = daily.mean() / downside * np.sqrt(252) if downside > 0 else 0

    m = {
        "Period": f"{df.day.iloc[0]:%d %b %Y} → {df.day.iloc[-1]:%d %b %Y} ({years:.1f} yrs)",
        "Trading days / trades": f"{len(df)} / {len(tr)}",
        "Starting capital": f"₹{capital0:,.0f}",
        "Final capital": f"₹{final:,.0f}",
        "Net P&L": f"₹{final - capital0:+,.0f} ({(final / capital0 - 1):+.1%})",
        "CAGR": f"{cagr:+.1%}",
        "Max drawdown": f"₹{dd.min():,.0f} ({ddp.min():.1%})",
        "Win rate": f"{len(wins) / len(tr):.1%}" if len(tr) else "-",
        "Avg win / avg loss": f"₹{wins.pnl.mean():,.0f} / ₹{losses.pnl.mean():,.0f}",
        "Profit factor": f"{pf:.2f}",
        "Expectancy / trade": f"₹{tr.pnl.mean():,.0f} ({tr.pnl_pts.mean():+.2f} pts gross)",
        "Largest win / loss": f"₹{tr.pnl.max():,.0f} / ₹{tr.pnl.min():,.0f}",
        "Max consecutive losses": str(streak(tr.pnl <= 0)),
        "Sharpe / Sortino (daily, ann.)": f"{sharpe:.2f} / {sortino:.2f}",
        "Total costs": f"₹{tr.cost.sum():,.0f} (₹{tr.cost.mean():,.0f}/trade)",
        "Gross P&L (before costs)": f"₹{tr.gross.sum():+,.0f}",
    }
    print(f"\n===== {idx.upper()} pivot strategy, {size} =====")
    print(f"Lots per trade: median {tr.lots.median():.0f}, max {tr.lots.max():,}  |  "
          f"capital deployed: median {(tr.deployed / tr.capital_before).median():.0%}")
    for k, v in m.items():
        print(f"{k:32s} {v}")
    print("\nExit reasons:\n", tr.groupby("reason").pnl.agg(["count", "sum", "mean"]).round(0))
    print("\nBy side:\n", tr.groupby("side").pnl.agg(["count", "sum", "mean"]).round(0))
    yr = tr.groupby(tr.day.dt.year).agg(trades=("pnl", "size"), net=("pnl", "sum"),
                                        win_rate=("pnl", lambda x: (x > 0).mean()))
    print("\nBy year:\n", yr.round(2))
    os.makedirs("output", exist_ok=True)
    print(f"\nSkipped days: {len(skips)}")
    sk = pd.DataFrame(skips, columns=["day", "reason"])
    sk["kind"] = sk.reason.str.replace(r" \(.*", "", regex=True).str.replace(r"^\d{4}-\d\d-\d\d: ", "", regex=True)
    sk.loc[sk.reason.str.contains("not in data"), "kind"] = "ATM strike not in data"
    for reason, n in sk.kind.value_counts().items():
        print(f"  {n:4d}  {reason}")
    sk.to_csv(f"output/skipped_{idx}.csv", index=False)

    tr.to_csv(f"output/trades_{idx}.csv", index=False)

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3], vertical_spacing=0.06,
                        subplot_titles=[f"{idx.upper()} pivot strategy – equity (start ₹{capital0:,.0f}, "
                                        f"{size}, net of costs)", "Drawdown"])
    fig.add_trace(go.Scatter(x=eq.index, y=eq.values, name="Equity", line=dict(color="#1565c0", width=1.5),
                             hovertemplate="%{x|%d %b %Y}<br>₹%{y:,.0f}<extra></extra>"), row=1, col=1)
    fig.add_hline(y=capital0, line=dict(color="grey", dash="dot", width=1), row=1, col=1)
    fig.add_trace(go.Scatter(x=dd.index, y=dd.values, name="Drawdown", fill="tozeroy",
                             line=dict(color="#c62828", width=1),
                             hovertemplate="%{x|%d %b %Y}<br>₹%{y:,.0f}<extra></extra>"), row=2, col=1)
    fig.update_yaxes(title_text="Capital (₹)", tickformat=",.0f", row=1, col=1)
    fig.update_yaxes(title_text="₹", tickformat=",.0f", row=2, col=1)
    txt = "<br>".join(f"<b>{k}</b>: {v}" for k, v in m.items())
    fig.add_annotation(text=txt, xref="paper", yref="paper", x=1.01, y=1, xanchor="left", yanchor="top",
                       showarrow=False, align="left", font=dict(size=11),
                       bordercolor="#ccc", borderwidth=1, bgcolor="white")
    fig.update_layout(template="plotly_white", height=800, showlegend=False,
                      margin=dict(l=70, r=380, t=60, b=40), hovermode="x unified")
    out = f"output/equity_{idx}.html"
    fig.write_html(out, include_plotlyjs="cdn")
    print(f"\nTrades: output/trades_{idx}.csv\nEquity curve: {out}")


if __name__ == "__main__":
    main()
