"""
Pause rule: after K consecutive losing trades, skip the next D trading days, then resume
(streak reset). NIFTY, 1 lot, step setup. Trades from output/trades_nifty_step.csv
(run backtest_all.py nifty 100000 step first).

Also: does a losing streak predict the next trade? (the only way a pause can add value)
and an in-sample / out-of-sample check (first 2 years vs the rest).
"""
import numpy as np
import pandas as pd

import pivot_backtest as pb
import backtest_all as ba

IS_END = pd.Timestamp("2021-11-01")
KS = [2, 3, 4, 5, 6, 7, 8]
DS = [1, 2, 3, 5, 10, 20]


def stats(p):
    eq = np.cumsum(p)
    dd = (eq - np.maximum.accumulate(np.r_[0, eq])[1:]).min() if len(p) else 0
    w, l = p[p > 0].sum(), -p[p < 0].sum()
    return p.sum(), dd, (w / l if l else np.nan)


def apply(tr, cal_pos, k, d):
    """Boolean mask of trades taken under the pause rule."""
    take, streak, resume = np.zeros(len(tr), bool), 0, -1
    for i, (pos, pnl) in enumerate(zip(cal_pos, tr.pnl.values)):
        if pos < resume:
            continue
        take[i] = True
        streak = streak + 1 if pnl < 0 else 0
        if streak >= k:
            resume, streak = pos + d + 1, 0
    return take


def main():
    tr = pd.read_csv("output/trades_nifty_step.csv", parse_dates=["day"]).sort_values("day")
    pb.DATA = pb.INDEX["nifty"][1]
    cal = pd.DatetimeIndex(sorted(set(ba.load_spot(pb.DATA).index.normalize())))
    cal = cal[(cal >= tr.day.min()) & (cal <= tr.day.max())]
    cal_pos = cal.get_indexer(tr.day)
    p = tr.pnl.values
    loss = p < 0

    # 1. does a streak predict the next trade?
    print(f"{len(tr)} trades, base win rate {np.mean(~loss):.1%}, avg ₹{p.mean():.0f}\n")
    print("After a streak of exactly >=n losses -> next trade:")
    streak = 0
    rec = []
    for i in range(len(p)):
        rec.append(streak)
        streak = streak + 1 if loss[i] else 0
    rec = np.array(rec)
    for n in range(0, 9):
        m = rec >= n if n else rec == 0
        print(f"  {'after a win' if n == 0 else f'after >={n} losses':18s} trades {m.sum():4d}  "
              f"win {np.mean(~loss[m]):5.1%}  avg ₹{p[m].mean():6.0f}  total ₹{p[m].sum():9,.0f}")

    # 2. grid
    base = stats(p)
    is_m = (tr.day < IS_END).values
    rows = []
    for k in KS:
        for d in DS:
            t = apply(tr, cal_pos, k, d)
            a, dd, pf = stats(p[t])
            a_is = p[t & is_m].sum() - p[is_m].sum()
            a_oos = p[t & ~is_m].sum() - p[~is_m].sum()
            rows.append(dict(rule=f"{k} losses -> pause {d}d", K=k, D=d, trades=t.sum(), skipped=(~t).sum(),
                             net=a, vs_base=a - base[0], dd=dd, dd_vs_base=dd - base[1], pf=pf,
                             skipped_pnl=p[~t].sum(), IS_gain=a_is, OOS_gain=a_oos))
    df = pd.DataFrame(rows)
    print(f"\nBaseline (no pause): net ₹{base[0]:,.0f}, max DD ₹{base[1]:,.0f}, PF {base[2]:.2f}\n")
    pd.set_option("display.width", 220)
    print(df.drop(columns=["K", "D"]).round(0).to_string(index=False))
    print("\nGain vs baseline (₹k), rows K losses, cols pause days:")
    print((df.pivot(index="K", columns="D", values="vs_base") / 1000).round(1).to_string())
    print("\nMax DD change vs baseline (₹k, + = smaller DD):")
    print((df.pivot(index="K", columns="D", values="dd_vs_base") / 1000).round(1).to_string())
    print(f"\nRules better than baseline: {(df.vs_base > 0).sum()}/{len(df)}; "
          f"better in BOTH IS and OOS: {((df.IS_gain > 0) & (df.OOS_gain > 0)).sum()}")
    nn = df[df.K == df.D]
    print("\nn losses -> pause n days:")
    print(nn[["rule", "trades", "net", "vs_base", "dd", "IS_gain", "OOS_gain"]].round(0).to_string(index=False))
    df.to_csv("output/test_loss_pause_nifty.csv", index=False)


if __name__ == "__main__":
    main()
