"""
Walk-forward test of stop-loss / trailing-stop methods for the NIFTY pivot strategy.

  1. Every trade's entry (signal, strike, entry price) is independent of the stop, so all trades
     are collected once (same data checks as backtest_all.py) together with the option's 1-min
     path from entry to 15:15, its 5-min ATR(14) at entry, and its 5-min candles.
  2. Each stop method x parameter is replayed on those paths.
  3. In-sample (IS) = first 2 years: pick the best parameter of each method by IS net P&L.
     Out-of-sample (OOS) = everything after: report how that pick performed.

All methods: initial stop = entry - D0; trailing starts once the trade is up D0 (1R);
stop only moves up; stop checked on each bar BEFORE that bar updates the trail;
wick-based exits fill at min(stop, bar open); time exit at the 15:15 bar open.
1 lot (65), costs from backtest_all.costs().

Usage: python optimize_stops.py [is_end=2021-11-01]
"""
import sys
import pickle
import os
import numpy as np
import pandas as pd

import pivot_backtest as pb
import backtest_all as ba

IS_END = sys.argv[1] if len(sys.argv) > 1 else "2021-11-01"
CACHE = "output/stop_paths_nifty.pkl"
LOT = 65


# ------------------------------------------------------------------ 1. collect trades
def collect():
    if os.path.exists(CACHE):
        return pickle.load(open(CACHE, "rb"))
    pb.INDEX_NAME, pb.DATA, pb.STRIKE_STEP, pb.LOT_SIZE = pb.INDEX["nifty"]
    pb.STOP_MODE = "fixed"
    trades, skipped = [], {}
    for day, expiry, sp, pv, opts, opts_prev, why in ba.valid_days():
        if why:
            continue
        try:
            r = pb.simulate(day, expiry, sp, pv, opts, opts_prev)
        except ValueError:
            continue
        t = r["trade"]
        if t is None:
            continue
        o = r["_plot"][1]                                     # contract bars <= 15:15
        end = pd.Timestamp(f"{day} 15:15")
        path = o[o.index >= t["entry_ts"]]
        if ba.option_gap(o, t["entry_ts"], end) > ba.MAX_OPT_GAP or path.index[-1] != end:
            skipped[day] = "option path incomplete"
            continue
        hist = o
        if opts_prev is not None:
            hp = opts_prev[(opts_prev.strike == t["strike"]) & (opts_prev.option_type == t["side"])]
            hist = pd.concat([hp.set_index("timestamp").sort_index(), o])
        atr, n, _ = pb.option_atr(hist[["open", "high", "low", "close"]], t["entry_ts"])
        if not atr == atr:
            skipped[day] = "no ATR"
            continue
        # min low of the last N COMPLETED 5-min candles, as known after each 1-min bar closes
        f5 = o.resample("5min", label="left", closed="left").agg({"low": "min"}).dropna()
        five = {}
        for N in (1, 2, 3, 4):
            v = []
            for ts in path.index:
                done = f5[f5.index + pd.Timedelta("5min") <= ts + pd.Timedelta("1min")]
                v.append(done.low.iloc[-N:].min() if len(done) else np.nan)
            five[N] = np.array(v)
        trades.append(dict(day=day, entry=t["entry"], side=t["side"], ts=path.index.values,
                           o=path.open.values, h=path.high.values, l=path.low.values,
                           c=path.close.values, atr=atr, five=five))
    pickle.dump((trades, skipped), open(CACHE, "wb"))
    return trades, skipped


# ------------------------------------------------------------------ 2. replay one stop method
def replay(tr, method, k, p):
    e, atr = tr["entry"], tr["atr"]
    O, H, L, C = tr["o"], tr["h"], tr["l"], tr["c"]
    D0 = p if method == "pts" else p * e if method == "pct" else k * atr
    stop, hi, hc, on = e - D0, e, e, False
    close_mode = method == "atr_close"
    last = len(O) - 1                                        # 15:15 bar
    for i in range(len(O)):
        if i == last:
            return O[i], "time"
        if close_mode:
            if C[i] <= stop:
                return C[i], "stop"
        elif L[i] <= stop:
            return min(stop, O[i]), "stop"
        hi, hc = max(hi, H[i]), max(hc, C[i])
        if not on and (hc if close_mode else hi) - e >= D0:
            on = True
        if not on or method == "none":
            continue
        if method in ("pts", "pct", "atr_high"):
            new = hi - D0
        elif method == "atr_close":
            new = hc - D0
        elif method == "candle_low":
            new = L[max(0, i - p + 1): i + 1].min()
        elif method == "5min_low":
            new = tr["five"][p][i]
        elif method == "giveback":
            new = e + p * (hi - e)
        if new == new:
            stop = max(stop, new)
    return C[-1], "end"


GRID = (
    [("pts", None, d) for d in (10, 15, 20, 25, 30, 40, 50, 60, 80)]
    + [("pct", None, x) for x in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50)]
    + [("atr_high", k, None) for k in (0.5, 1, 1.5, 2, 2.5, 3, 4, 5)]
    + [("atr_close", k, None) for k in (0.5, 1, 1.5, 2, 3, 4)]
    + [("candle_low", k, n) for k in (1, 2, 3) for n in (2, 3, 5, 8, 10, 15)]
    + [("5min_low", k, n) for k in (1, 2, 3) for n in (1, 2, 3, 4)]
    + [("giveback", k, x) for k in (1, 2, 3) for x in (0.3, 0.5, 0.7)]
    + [("none", k, None) for k in (1, 2, 3, 4, 6)]
)
NAMES = {"pts": "Fixed points trail", "pct": "% of premium trail", "atr_high": "ATR trail (candle high)",
         "atr_close": "ATR trail (close-based)", "candle_low": "Last-N 1-min candle lows",
         "5min_low": "Last-N 5-min candle lows", "giveback": "Keep x% of max profit",
         "none": "ATR stop, no trailing"}


def label(m, k, p):
    if m == "pts":
        return f"SL/trail {p} pts"
    if m == "pct":
        return f"SL/trail {p:.0%} of premium"
    if m in ("atr_high", "atr_close"):
        return f"{k}x ATR"
    if m == "none":
        return f"SL {k}x ATR, exit 15:15"
    if m == "giveback":
        return f"SL {k}x ATR, keep {p:.0%}"
    return f"SL {k}x ATR, last {p} candles"


def stats(pnl, days):
    if len(pnl) == 0:
        return dict(trades=0, net=0, pf=np.nan, win=np.nan, dd=0, avg=0)
    eq = np.cumsum(pnl)
    dd = (eq - np.maximum.accumulate(np.r_[0, eq])[1:]).min()
    w, l = pnl[pnl > 0].sum(), -pnl[pnl <= 0].sum()
    yrs = pd.Series(pnl, index=pd.to_datetime(days)).groupby(lambda d: d.year).sum()
    return dict(trades=len(pnl), net=pnl.sum(), pf=w / l if l else np.inf, win=(pnl > 0).mean(),
                dd=dd, avg=pnl.mean(), pos_years=f"{(yrs > 0).sum()}/{len(yrs)}")


def main():
    trades, skipped = collect()
    days = np.array([t["day"] for t in trades])
    is_mask = days < IS_END
    print(f"{len(trades)} trades ({is_mask.sum()} in-sample < {IS_END}, {(~is_mask).sum()} out-of-sample); "
          f"{len(skipped)} dropped: {pd.Series(skipped).value_counts().to_dict()}")

    res = []
    for m, k, p in GRID:
        pnl = np.empty(len(trades))
        for i, t in enumerate(trades):
            x, _ = replay(t, m, k, p)
            pnl[i] = (x - t["entry"]) * LOT - ba.costs(t["entry"], x, LOT)
        res.append(dict(method=m, k=k, p=p, label=label(m, k, p), pnl=pnl,
                        IS=stats(pnl[is_mask], days[is_mask]), OOS=stats(pnl[~is_mask], days[~is_mask]),
                        ALL=stats(pnl, days)))

    # best parameter of each method, chosen on IN-SAMPLE net P&L only
    best = {}
    for r in res:
        if r["method"] not in best or r["IS"]["net"] > best[r["method"]]["IS"]["net"]:
            best[r["method"]] = r

    def row(r, extra=""):
        a, b = r["IS"], r["OOS"]
        return (f"{NAMES[r['method']]:26s} {r['label']:28s} | IS ₹{a['net']:>8,.0f} PF {a['pf']:4.2f} "
                f"DD ₹{a['dd']:>8,.0f} | OOS ₹{b['net']:>8,.0f} PF {b['pf']:4.2f} win {b['win']:.0%} "
                f"DD ₹{b['dd']:>8,.0f} yrs+ {b['pos_years']}{extra}")

    print("\n=== Best parameter per method (picked on IN-SAMPLE), and its OUT-OF-SAMPLE result ===")
    for r in sorted(best.values(), key=lambda r: -r["IS"]["net"]):
        print(row(r))

    base = [r for r in res if (r["method"], r["p"]) == ("pts", 30) or (r["method"], r["k"]) == ("atr_high", 1)]
    print("\n=== Baselines (current strategy) ===")
    for r in base:
        print(row(r))

    print("\n=== Robustness: every parameter of each method (IS net / OOS net) ===")
    for m in NAMES:
        cells = [f"{r['label'].replace('SL ', '')}: {r['IS']['net'] / 1000:+.0f}k/{r['OOS']['net'] / 1000:+.0f}k"
                 for r in res if r["method"] == m]
        print(f"{NAMES[m]}:\n   " + "\n   ".join("   ".join(cells[i:i + 4]) for i in range(0, len(cells), 4)))

    out = pd.DataFrame([dict(method=NAMES[r["method"]], params=r["label"],
                             **{f"{s}_{k}": v for s in ("IS", "OOS", "ALL") for k, v in r[s].items()})
                        for r in res])
    out.to_csv("output/stop_optimization_nifty.csv", index=False)
    pickle.dump(dict(res=res, best=best, days=days, is_end=IS_END), open("output/stop_opt_results.pkl", "wb"))
    print("\nAll results: output/stop_optimization_nifty.csv")


if __name__ == "__main__":
    main()
