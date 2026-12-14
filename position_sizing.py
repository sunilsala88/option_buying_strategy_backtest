"""
Position sizing for the NIFTY pivot strategy (step stop: SL 30, +40 -> entry+10, exit 15:15).

Risk-% sizing with compounding: before each trade
    lots = floor(risk% x equity / risk_per_lot),   risk_per_lot = 30 pts x 65 + round-trip costs
capped so that the premium paid <= equity (option buying, no leverage), and at least 1 lot.
Also fixed-lot sizing (no compounding) for reference.

Monte Carlo: the trade order is reshuffled N times (bootstrap with replacement) to show the
range of drawdowns / outcomes the same edge could have produced.
Uses the trade paths cached by optimize_stops.py.
"""
import math
import pickle
import numpy as np
import pandas as pd

import backtest_all as ba
from optimize_stops import CACHE, LOT
from compare_step_stop import replay

CAPITAL, FREEZE = 100_000, 1800
SL = 30
RISKS = [0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 15]
N_MC = 2000
rng = np.random.default_rng(7)


def load():
    trades, _ = pickle.load(open(CACHE, "rb"))
    rows = []
    for t in trades:
        x, _ = replay(t, SL, 10)
        rows.append((pd.Timestamp(t["day"]), t["entry"], x))
    return pd.DataFrame(rows, columns=["day", "entry", "exit"])


def pnl_for(entry, exit_, lots):
    q = lots * LOT
    return (exit_ - entry) * q - ba.costs(entry, exit_, q, FREEZE)


def run(df, risk=None, fixed=None, order=None):
    e, x = df.entry.values, df.exit.values
    idx = order if order is not None else np.arange(len(df))
    eq, peak, mdd, lots_used = CAPITAL, CAPITAL, 0.0, []
    curve = np.empty(len(idx))
    for k, i in enumerate(idx):
        if fixed:
            lots = fixed
        else:
            per_lot = SL * LOT + ba.costs(e[i], e[i] - SL, LOT)
            lots = max(1, math.floor(risk / 100 * eq / per_lot))
            lots = max(1, min(lots, math.floor(eq / (e[i] * LOT)) if e[i] > 0 else lots))
        eq += pnl_for(e[i], x[i], lots)
        if eq <= 0:
            curve[k:] = 0
            return curve, -1.0, lots_used
        peak = max(peak, eq)
        mdd = min(mdd, eq / peak - 1)
        curve[k] = eq
        lots_used.append(lots)
    return curve, mdd, lots_used


def main():
    df = load()
    yrs = (df.day.iloc[-1] - df.day.iloc[0]).days / 365.25
    print(f"{len(df)} trades, {yrs:.1f} yrs; 1-lot net check: "
          f"₹{sum(pnl_for(a, b, 1) for a, b in zip(df.entry, df.exit)):,.0f}")

    # per-trade return in R (multiples of the 1-lot risk) -> Kelly
    per_lot = SL * LOT
    R = np.array([pnl_for(a, b, 1) for a, b in zip(df.entry, df.exit)]) / per_lot
    fs = np.linspace(0.001, 0.30, 300)
    g = [np.mean(np.log1p(f * R)) if (1 + f * R).min() > 0 else -np.inf for f in fs]
    kelly = fs[int(np.argmax(g))]
    print(f"avg trade {R.mean():+.3f}R, win {np.mean(R > 0):.0%}, full Kelly ≈ risk {kelly:.1%} per trade\n")

    out = []
    configs = [("fixed", n) for n in (1, 2, 3)] + [("risk", r) for r in RISKS] + [("risk", round(kelly * 100, 1))]
    for kind, v in configs:
        kw = dict(fixed=v) if kind == "fixed" else dict(risk=v)
        curve, mdd, lots = run(df, **kw)
        final = curve[-1]
        cagr = ((final / CAPITAL) ** (1 / yrs) - 1) * 100 if final > 0 else -100
        # Monte Carlo on reshuffled trade order
        mc_dd, mc_final = [], []
        for _ in range(N_MC):
            c, d, _ = run(df, order=rng.integers(0, len(df), len(df)), **kw)
            mc_dd.append(d)
            mc_final.append(c[-1])
        mc_dd, mc_final = np.array(mc_dd) * 100, np.array(mc_final)
        mc_cagr = np.where(mc_final > 0, ((np.maximum(mc_final, 1) / CAPITAL) ** (1 / yrs) - 1) * 100, -100)
        out.append({"sizing": f"{v} lot fixed" if kind == "fixed" else f"risk {v}%/trade",
                    "final ₹": final, "CAGR %": cagr, "MaxDD %": mdd * 100,
                    "CAGR/DD": cagr / -(mdd * 100) if mdd < 0 else np.nan,
                    "lots median/max": f"{int(np.median(lots))}/{max(lots)}",
                    "MC median CAGR %": np.median(mc_cagr), "MC 5% worst CAGR %": np.percentile(mc_cagr, 5),
                    "MC median DD %": np.median(mc_dd), "MC 95% worst DD %": np.percentile(mc_dd, 5),
                    "P(DD>40%)": np.mean(mc_dd < -40) * 100, "P(loss)": np.mean(mc_final < CAPITAL) * 100})
    res = pd.DataFrame(out)
    pd.set_option("display.width", 250)
    print(res.round(1).to_string(index=False))
    res.to_csv("output/position_sizing_nifty.csv", index=False)


if __name__ == "__main__":
    main()
