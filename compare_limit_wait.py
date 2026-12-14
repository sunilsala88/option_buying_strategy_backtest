"""
Limit entry: how long to keep the order alive (1 / 5 / 10 min) before cancelling, for several
limit prices (LTP at signal + pad; negative pad = wait for a pullback). Compared with MARKET.
NIFTY, 1 lot, step stop (SL 30, +40 -> entry+10, exit 15:15).

Fill model on each minute k = 0..WAIT-1 after the signal bar:
  open <= L -> fill at open (+ slippage, capped at L); else low <= L -> fill at L; else next minute.
Not filled after WAIT minutes -> cancelled, no trade that day. The stop/exit replay starts on
the fill bar. A fill on the 15:15 bar is not allowed.
"""
import os
import pickle
import numpy as np
import pandas as pd

import backtest_all as ba
from compare_step_stop import replay
from compare_entry_orders import collect

LOT = 65
CACHE = "output/entry_paths_nifty.pkl"
PADS = [-5, -3, -2, -1, 0, 1, 2, 5]
WAITS = [1, 5, 10]
SLIPS = [0, 0.5, 1]


def fill(t, pad, wait, s):
    """(bar index, fill price) or None."""
    L = t["ltp"] + pad
    for k in range(min(wait, len(t["o"]) - 1)):
        if t["o"][k] <= L:
            return k, min(t["o"][k] + s, L)
        if t["l"][k] <= L:
            return k, L
    return None


def trade_pnl(t, k, px):
    tt = dict(t, entry=px, o=t["o"][k:], h=t["h"][k:], l=t["l"][k:], c=t["c"][k:])
    x, _ = replay(tt, 30, 10)
    return (x - px) * LOT - ba.costs(px, x, LOT)


def summary(pnl, filled, n, delay):
    eq = np.cumsum(pnl)
    dd = (eq - np.maximum.accumulate(np.r_[0, eq])[1:]).min()
    tr = pnl[filled]
    return dict(filled=int(filled.sum()), missed=n - int(filled.sum()), avg_wait=np.mean(delay) if delay else 0,
                net=pnl.sum(), dd=dd, pf=tr[tr > 0].sum() / -tr[tr < 0].sum(), win=(tr > 0).mean() * 100,
                per_trade=tr.mean())


def main():
    if os.path.exists(CACHE):
        trades = pickle.load(open(CACHE, "rb"))
    else:
        trades = collect()
        pickle.dump(trades, open(CACHE, "wb"))
    n = len(trades)
    mkt0 = np.array([trade_pnl(t, 0, t["o"][0]) for t in trades])

    rows = []
    for s in SLIPS:
        pnl = np.array([trade_pnl(t, 0, t["o"][0] + s) for t in trades])
        rows.append(dict(order="MARKET", wait="-", slip=s, **summary(pnl, np.ones(n, bool), n, [0]),
                         missed_mkt_pnl=0))
        for pad in PADS:
            for w in WAITS:
                pnl, ok, delay = np.zeros(n), np.zeros(n, bool), []
                for i, t in enumerate(trades):
                    f = fill(t, pad, w, s)
                    if f:
                        pnl[i], ok[i] = trade_pnl(t, *f), True
                        delay.append(f[0])
                rows.append(dict(order=f"LIMIT LTP{pad:+d}", wait=f"{w} min", slip=s,
                                 **summary(pnl, ok, n, delay), missed_mkt_pnl=mkt0[~ok].sum()))
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    print(df.round(1).to_string(index=False))
    df.to_csv("output/compare_limit_wait_nifty.csv", index=False)


if __name__ == "__main__":
    main()
