"""
Entry order type: MARKET vs LIMIT (= option LTP at the signal + pad), NIFTY, 1 lot, step stop
(SL 30, +40 -> stop to entry+10, exit 15:15).

LTP at signal = close of the option's 1-min bar at the signal bar (what you see when the spot
bar closes and the signal fires). The order reaches the market at the next bar.
  MARKET     : fills at the next bar open + slippage s (s = spread/impact, unknown from OHLC,
               so several values are shown).
  LIMIT pad P: L = LTP + P. Next bar: open <= L -> fill at open (+ s, it is marketable);
               else low <= L -> fill at L; else the order is cancelled after 1 minute (no trade).
               With P large enough this is identical to a market order (current backtest: P=30).
Stop / exit logic after the fill is the same replay used for the step setup.
"""
import pandas as pd
import numpy as np

import pivot_backtest as pb
import backtest_all as ba
from compare_step_stop import replay

LOT = 65
SLIPS = [0, 0.5, 1, 2]
PADS = [0, 1, 2, 3, 5, 10, 20, 30]


def collect():
    pb.INDEX_NAME, pb.DATA, pb.STRIKE_STEP, pb.LOT_SIZE = pb.INDEX["nifty"]
    pb.STOP_MODE = "fixed"
    rows = []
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
        o = r["_plot"][1]
        end = pd.Timestamp(f"{day} 15:15")
        path = o[o.index >= t["entry_ts"]]
        if ba.option_gap(o, t["entry_ts"], end) > ba.MAX_OPT_GAP or path.index[-1] != end:
            continue
        before = o[o.index < t["entry_ts"]]
        if before.empty:
            continue
        rows.append(dict(day=day, ltp=before.close.iloc[-1], ltp_age=(t["entry_ts"] - before.index[-1]).seconds // 60,
                         entry=path.open.iloc[0], o=path.open.values, h=path.high.values,
                         l=path.low.values, c=path.close.values))
    return rows


def pnl_from(t, fill, s):
    tt = dict(t, entry=fill)
    x, why = replay(tt, 30, 10)
    return (x - fill) * LOT - ba.costs(fill + s, x, LOT) - s * LOT * 0, why  # s already in fill


def run(trades, pad, s):
    pnl, filled, at_limit = [], 0, 0
    for t in trades:
        if pad is None or t["o"][0] <= t["ltp"] + pad:
            fill = t["o"][0] + s
            if pad is not None:
                fill = min(fill, t["ltp"] + pad)
        elif t["l"][0] <= t["ltp"] + pad:
            fill, at_limit = t["ltp"] + pad, at_limit + 1
        else:
            pnl.append(0.0)
            continue
        filled += 1
        x, _ = replay(dict(t, entry=fill), 30, 10)
        pnl.append((x - fill) * LOT - ba.costs(fill, x, LOT))
    pnl = np.array(pnl)
    eq = np.cumsum(pnl)
    dd = (eq - np.maximum.accumulate(np.r_[0, eq])[1:]).min()
    traded = pnl[pnl != 0]
    return dict(filled=filled, missed=len(trades) - filled, at_limit=at_limit, net=pnl.sum(), dd=dd,
                pf=traded[traded > 0].sum() / -traded[traded < 0].sum(), win=(traded > 0).mean() * 100)


def main():
    trades = collect()
    gap = np.array([t["entry"] - t["ltp"] for t in trades])
    print(f"{len(trades)} trades. Next-bar open minus LTP at signal (pts):")
    print(pd.Series(gap).describe(percentiles=[.01, .05, .25, .5, .75, .95, .99]).round(2).to_string())
    for p in (1, 2, 3, 5, 10, 20, 30):
        print(f"  open > LTP+{p:<2}: {np.mean(gap > p) * 100:5.1f}% of trades")
    print(f"  LTP bar older than 1 min (illiquid strike): {sum(t['ltp_age'] > 1 for t in trades)}")

    rows = []
    for s in SLIPS:
        rows.append(dict(order="MARKET", slip=s, **run(trades, None, s)))
        for p in PADS:
            rows.append(dict(order=f"LIMIT LTP+{p}", slip=s, **run(trades, p, s)))
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(df.round(2).to_string(index=False))
    df.to_csv("output/compare_entry_orders_nifty.csv", index=False)

    # which trades does a tight limit miss? are they winners or losers (under a market fill)?
    for p in (0, 2, 5):
        miss = [t for t in trades if t["o"][0] > t["ltp"] + p and t["l"][0] > t["ltp"] + p]
        mp = [(replay(t, 30, 10)[0] - t["entry"]) * LOT - ba.costs(t["entry"], replay(t, 30, 10)[0], LOT) for t in miss]
        print(f"LIMIT LTP+{p}: misses {len(miss)} trades; those trades at market made ₹{sum(mp):,.0f} "
              f"(win {np.mean(np.array(mp) > 0) * 100:.0f}%)")


if __name__ == "__main__":
    main()
