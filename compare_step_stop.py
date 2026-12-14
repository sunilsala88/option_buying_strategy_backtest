"""
No trailing (stop only, exit 15:15) vs a single stop move after a +TRIGGER point move.

Uses the trade paths cached by optimize_stops.py (run that first).
Single move: once the option high reaches entry + TRIGGER, the stop jumps ONCE to entry + LOCK
(LOCK=0 -> breakeven) and stays there; exit on stop or at the 15:15 bar open.
Same bar conventions as the backtest: stop checked before the bar can move it,
wick exits fill at min(stop, open).
"""
import pickle
import numpy as np
import pandas as pd

import backtest_all as ba
from optimize_stops import stats, CACHE, LOT

TRIGGER = 40
IS_END = "2021-11-01"


def replay(t, init, lock):
    e = t["entry"]
    D0 = init if isinstance(init, (int, float)) else float(init.split("x")[0]) * t["atr"]  # "1xATR"
    stop, moved = e - D0, False
    O, H, L = t["o"], t["h"], t["l"]
    for i in range(len(O)):
        if i == len(O) - 1:
            return O[i], "time 15:15"
        if L[i] <= stop:
            return min(stop, O[i]), "stop moved" if moved else "initial stop"
        if lock is not None and not moved and H[i] - e >= TRIGGER:
            stop, moved = max(stop, e + lock), True
    return t["c"][-1], "end"


def main():
    trades, _ = pickle.load(open(CACHE, "rb"))
    days = pd.to_datetime([t["day"] for t in trades])
    is_m = np.array(days < IS_END)
    rows = []
    for init in (30, "1xATR"):
        for lock in (None, 0, 10, 20, 30):
            pnl, why = np.empty(len(trades)), []
            for i, t in enumerate(trades):
                x, r = replay(t, init, lock)
                pnl[i] = (x - t["entry"]) * LOT - ba.costs(t["entry"], x, LOT)
                why.append(r)
            s = pd.Series(pnl, index=days)
            oos = s[~is_m]
            name = (f"SL {init}{' pts' if init == 30 else ''} | "
                    + ("no trailing" if lock is None else
                       f"+{TRIGGER} → stop to {'breakeven' if lock == 0 else f'entry+{lock}'}"))
            a, b, c = stats(pnl[is_m], days[is_m]), stats(pnl[~is_m], days[~is_m]), stats(pnl, days)
            yr = s.groupby(s.index.year).sum()
            w = pd.Series(why).value_counts()
            rows.append(dict(name=name, IS=a["net"], OOS=b["net"], ALL=c["net"], PF=c["pf"], win=c["win"],
                             DD=c["dd"], OOS_PF=b["pf"], OOS_DD=b["dd"], yrs=f"{(yr > 0).sum()}/{len(yr)}",
                             no_top10=oos.sum() - oos.nlargest(10).sum(),
                             moved=w.get("stop moved", 0), init_stop=w.get("initial stop", 0),
                             t1515=w.get("time 15:15", 0), byyear=(yr / 1000).round(1).to_dict()))
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(df.drop(columns="byyear").round(2).to_string(index=False))
    print()
    for r in rows:
        print(f"{r['name']:45s} {r['byyear']}")
    df.to_csv("output/compare_step_stop_nifty.csv", index=False)


if __name__ == "__main__":
    main()
