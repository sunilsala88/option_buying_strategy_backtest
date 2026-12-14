"""
Download 1-min NIFTY spot + option data from Fyers for one expiry, in the same
format as data/<expiry>/{spot_1min,options_1min}.parquet.

Usage: python download_expiry.py 2026-11-23 NSE:NIFTY26NOV [from_date] [to_date]
       python download_expiry.py 2026-11-23 NSE:BANKNIFTY26NOV   (-> data_banknifty/)
  - 2nd arg is the Fyers symbol prefix for that expiry (weekly e.g. NSE:NIFTY26N17,
    monthly e.g. NSE:NIFTY26NOV) - check https://public.fyers.in/sym_details/NSE_FO.csv
  - from_date defaults to the day after the previous expiry folder; to_date to today.
"""
import os
import sys
import glob
import time
import json
from datetime import date, timedelta
import pandas as pd

from login1 import get_fyers

HERE = os.path.dirname(os.path.abspath(__file__))
# per index: data folder, spot symbol, strike step, strikes stored = spot range +/- this
INDEX = {
    "NIFTY": (os.path.join(HERE, "data"), "NSE:NIFTY50-INDEX", 50, 1000),
    "BANKNIFTY": (os.path.join(HERE, "data_banknifty"), "NSE:NIFTYBANK-INDEX", 100, 2000),
}


def history(fyers, symbol, frm, to):
    for attempt in range(5):
        r = fyers.history({"symbol": symbol, "resolution": "1", "date_format": "1",
                           "range_from": frm, "range_to": to, "cont_flag": "1"})
        if r.get("s") == "ok":
            break
        if r.get("s") == "no_data":
            return pd.DataFrame()
        time.sleep(1 + attempt)
    else:
        raise RuntimeError(f"{symbol}: {r}")
    c = r.get("candles") or []
    if not c:
        return pd.DataFrame()
    df = pd.DataFrame(c, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = (pd.to_datetime(df.timestamp, unit="s", utc=True)
                       .dt.tz_convert("Asia/Kolkata").dt.tz_localize(None).astype("datetime64[ms]"))
    # Fyers sometimes returns the current day's bars twice
    return df.drop_duplicates("timestamp", keep="last").sort_values("timestamp", ignore_index=True)


def main():
    expiry, prefix = sys.argv[1], sys.argv[2]
    DATA, SPOT_SYMBOL, STRIKE_STEP, STRIKE_RANGE = INDEX["BANKNIFTY" if "BANKNIFTY" in prefix else "NIFTY"]
    prev = [os.path.basename(p.rstrip("/")) for p in glob.glob(DATA + "/20*/")]
    prev = sorted(e for e in prev if e < expiry)
    frm = sys.argv[3] if len(sys.argv) > 3 else (
        (date.fromisoformat(prev[-1]) + timedelta(days=1)).isoformat() if prev else expiry)
    to = sys.argv[4] if len(sys.argv) > 4 else min(expiry, date.today().isoformat())
    print(f"expiry {expiry}  prefix {prefix}  {frm} -> {to}")

    fyers = get_fyers()
    spot = history(fyers, SPOT_SYMBOL, frm, to)
    if spot.empty:
        raise SystemExit("no spot data in range")
    spot = spot.drop(columns="volume").set_index("timestamp")
    print(f"spot: {len(spot)} bars, days {sorted(set(spot.index.strftime('%Y-%m-%d')))}")

    lo = int((spot.low.min() - STRIKE_RANGE) // STRIKE_STEP * STRIKE_STEP)
    hi = int(-(-(spot.high.max() + STRIKE_RANGE) // STRIKE_STEP) * STRIKE_STEP)
    frames = []
    for strike in range(lo, hi + 1, STRIKE_STEP):
        for ot in ("CE", "PE"):
            sym = f"{prefix}{strike}{ot}"
            d = history(fyers, sym, frm, to)
            time.sleep(0.12)
            if d.empty:
                print(f"  {sym}: no data")
                continue
            d["oi"] = 0  # history API does not return OI for 1-min bars
            d["symbol"], d["strike"], d["option_type"] = sym, strike, ot
            frames.append(d)
    opts = pd.concat(frames, ignore_index=True)
    opts["volume"] = opts.volume.astype("int64")
    opts["oi"] = opts.oi.astype("int64")
    opts["strike"] = opts.strike.astype("int32")
    opts["option_type"] = opts.option_type.astype("category")
    opts["expiry"] = pd.Timestamp(expiry).as_unit("ms")
    opts = opts[["timestamp", "open", "high", "low", "close", "volume", "oi",
                 "symbol", "strike", "option_type", "expiry"]]

    out = os.path.join(DATA, expiry)
    os.makedirs(out, exist_ok=True)
    spot.to_parquet(os.path.join(out, "spot_1min.parquet"))
    opts.to_parquet(os.path.join(out, "options_1min.parquet"), index=False)
    print(f"saved {out}: {len(spot)} spot bars, {len(opts)} option bars, "
          f"strikes {lo}-{hi}, {opts.symbol.nunique()} symbols")

    ej = os.path.join(DATA, "all_expiries.json")
    if os.path.exists(ej):
        ex = json.load(open(ej))
        if expiry not in ex:
            json.dump(sorted(ex + [expiry]), open(ej, "w"))


if __name__ == "__main__":
    main()
