"""
2 lots: hold both to the stop / 15:15  vs  book 1 lot when the premium doubles, hold the other.

Stop setup for every variant (the current "step" setup): SL 30 pts; once the option high is
+40 over entry the stop jumps once to entry+10; no further trailing; time exit at the 15:15 bar open.
Partial exit: limit at 2 x entry. Fills at the target, or at the bar open if the bar opens above it.
Bar order is conservative, as in the backtest: the stop is checked first, then the target, then
the stop move.
Uses the trade paths cached by optimize_stops.py.
"""
import pickle
import numpy as np
import pandas as pd
import plotly.graph_objects as go

import backtest_all as ba
from optimize_stops import CACHE, LOT

SL, TRIGGER, LOCK = 30, 40, 10
CAPITAL = 100_000


def replay(t, partial):
    """Return list of (exit_price, qty, reason) fills for a 2-lot position."""
    e = t["entry"]
    stop, moved, open_qty, fills = e - SL, False, 2 * LOT, []
    O, H, L = t["o"], t["h"], t["l"]
    for i in range(len(O)):
        if i == len(O) - 1:
            fills.append((O[i], open_qty, "time 15:15"))
            return fills
        if L[i] <= stop:
            fills.append((min(stop, O[i]), open_qty, "locked stop" if moved else "stop loss"))
            return fills
        if partial and open_qty == 2 * LOT and H[i] >= 2 * e:
            fills.append((max(2 * e, O[i]), LOT, "target 2x"))
            open_qty = LOT
        if not moved and H[i] - e >= TRIGGER:
            stop, moved = max(stop, e + LOCK), True
    fills.append((t["c"][-1], open_qty, "end"))
    return fills


def trade_pnl(t, fills):
    e, q = t["entry"], 2 * LOT
    gross = sum((x - e) * qty for x, qty, _ in fills)
    # one buy order of 130, one sell order per fill
    cost = ba.costs(e, 0, q) - 20 * 1.18 + sum(ba.costs(0, x, qty) - 20 * 1.18 for x, qty, _ in fills)
    return gross - cost


def stats(pnl, days):
    eq = CAPITAL + np.cumsum(pnl)
    peak = np.maximum.accumulate(np.r_[CAPITAL, eq])[1:]
    dd = eq - peak
    i = dd.argmin()
    yrs = (days[-1] - days[0]).days / 365.25
    w, l = pnl[pnl > 0], pnl[pnl <= 0]
    d = pd.Series(pnl, index=days).groupby(level=0).sum()
    daily = d.reindex(pd.bdate_range(days[0], days[-1]), fill_value=0) / CAPITAL
    return {"Net P&L": pnl.sum(), "Return %": pnl.sum() / CAPITAL * 100,
            "CAGR %": ((eq[-1] / CAPITAL) ** (1 / yrs) - 1) * 100,
            "Max DD": dd.min(), "Max DD %": (dd / peak).min() * 100, "DD date": days[i].date(),
            "Return / MaxDD": pnl.sum() / -dd.min(),
            "Win %": len(w) / len(pnl) * 100, "Avg win": w.mean(), "Avg loss": l.mean(),
            "PF": w.sum() / -l.sum(), "Expectancy": pnl.mean(), "Best": pnl.max(), "Worst": pnl.min(),
            "Sharpe": daily.mean() / daily.std() * np.sqrt(252)}


def main():
    trades, _ = pickle.load(open(CACHE, "rb"))
    days = pd.to_datetime([t["day"] for t in trades])
    out, curves, reasons = {}, {}, {}
    for name, partial in (("2 lots, no partial (EOD)", False), ("2 lots, book half at 2x", True)):
        pnl, why = np.empty(len(trades)), []
        for k, t in enumerate(trades):
            f = replay(t, partial)
            pnl[k] = trade_pnl(t, f)
            why.append(" + ".join(r for _, _, r in f))
        out[name] = stats(pnl, days)
        curves[name] = pd.Series(CAPITAL + np.cumsum(pnl), index=days)
        reasons[name] = pd.Series(why).value_counts()
        s = pd.Series(pnl, index=days)
        out[name]["by year"] = (s.groupby(s.index.year).sum() / 1000).round(1).to_dict()
        if partial:
            hit = np.array(["target 2x" in w for w in why])
            out[name]["2x trades"] = hit.sum()
            base = np.array([trade_pnl(t, replay(t, False)) for t in trades])
            out[name]["2x trades: P&L vs no partial"] = (pnl[hit] - base[hit]).sum()

    df = pd.DataFrame(out)
    pd.set_option("display.width", 200, "display.max_colwidth", 80)
    print(df.to_string())
    for n, r in reasons.items():
        print(f"\n{n}:\n{r.to_string()}")

    fig = go.Figure()
    for n, c in curves.items():
        fig.add_scatter(x=c.index, y=c.values, name=n, mode="lines")
    fig.update_layout(title="NIFTY pivot strategy, 2 lots: partial exit at 2x vs hold to EOD",
                      yaxis_title="Capital (₹)", template="plotly_white", hovermode="x unified")
    fig.write_html("output/equity_nifty_partial_compare.html")
    df.to_csv("output/compare_partial_exit_nifty.csv")
    pd.DataFrame(curves).to_csv("output/equity_nifty_partial_compare.csv")


if __name__ == "__main__":
    main()
