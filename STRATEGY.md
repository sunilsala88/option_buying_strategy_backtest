# NIFTY Pivot Breakout – ATM Option Buying
## Live implementation spec (Fyers broker via OpenAlgo)

This file is the full specification for building the live strategy as a Python script that uses the **OpenAlgo** SDK (`pip install openalgo`), with **Fyers** connected as the broker in OpenAlgo. All rules come from the backtest research in this repo (Nov 2019 – Nov 2026). Where the live behaviour must differ from the backtest, this spec says so.

---

## 1. Strategy in one paragraph
Each morning, compute classic floor pivots (P, R1–R3, S1–S3) from the previous session of the NIFTY spot index. At 09:30, drop every level within 100 points of the spot price. From then on, the first time a 1-minute spot bar touches a remaining level above, buy the ATM call. The first time a bar touches a remaining level below, buy the ATM put. Use the nearest weekly expiry, at most one trade a day. The stop is 30 premium points below entry. When the premium has risen 40 points, move the stop once to entry + 10. Otherwise hold until 15:15 and exit. No targets, no partial exits, no trailing.

---

## 2. Setup

### 2.1 Environment
- **OpenAlgo server:** running locally (default `http://127.0.0.1:5000`, WebSocket `ws://127.0.0.1:8765`) with the Fyers broker configured (`BROKER_API_KEY`, `BROKER_API_SECRET`, redirect `http://127.0.0.1:5000/fyers/callback`).
- **Daily login:** log in to Fyers through the OpenAlgo UI **every morning before 09:00**, because Fyers tokens expire daily.
- **Python:** 3.12+, `pip install openalgo pandas`. **Pin the SDK version** you test with.
  - Check method signatures with `inspect.signature(client.placeorder)`. SDK examples use `price_type=` and `order_id=`, while the REST API uses `pricetype` and `orderid`.
- **Client:**
  ```python
  from openalgo import api
  client = api(api_key=os.environ["OPENALGO_API_KEY"],
               host=os.environ.get("OPENALGO_HOST", "http://127.0.0.1:5000"))
  ```
- **Running it:** either as an OpenAlgo **Python Strategy Hosting** job (schedule 09:00–15:25 IST, Mon–Fri; it injects `OPENALGO_API_KEY`, `OPENALGO_HOST`, `STRATEGY_NAME`), or as your own cron or launchd job.
- **Secrets:** never hard-code API keys or broker credentials in the script. Use environment variables or `.env`, and keep `.env` out of version control.

### 2.2 Configuration (top of the script)
| Name | Value | Meaning |
|---|---|---|
| `STRATEGY` | `"pivot_atm_buy"` | OpenAlgo strategy tag on every order |
| `UNDERLYING` | `"NIFTY"`, exchange `"NSE_INDEX"` | Spot index |
| `OPT_EXCHANGE` | `"NFO"` | Options exchange |
| `PRODUCT` | `"MIS"` | Intraday (broker auto-square-off is the safety net) |
| `STRIKE_STEP` | `50` | NIFTY strike interval |
| `LEVEL_BUFFER` | `100` | Ignore levels within 100 pts of spot at 09:30 |
| `SL_PTS` | `30` | Initial stop distance (option points) |
| `MOVE_TRIGGER` | `40` | Move the stop when the premium is up this much |
| `MOVE_LOCK` | `10` | New stop = entry + 10 |
| `LIMIT_PAD_PTS` / `LIMIT_PAD_PCT` | `5` / `0.05` | Entry limit = LTP + max(5, 5% of LTP) |
| `FILL_TIMEOUT_S` | `60` | Cancel the entry if not filled in 60 s |
| `SL_LIMIT_BUFFER` | `max(5, 10% of stop)` | Stop-limit order: limit = trigger − buffer |
| `SCAN_START` | `09:30` | First bar checked for a signal |
| `LAST_SIGNAL_BAR` | `15:09` | Last signal bar (entry by 15:10) |
| `EXIT_TIME` | `15:15:00` | Time exit |
| `CAPITAL_PER_LOT` | `100000` | ₹1 lakh per lot |
| `MAX_LOTS` | user-set hard cap, e.g. `5` | Safety cap |
| `MODE` | `"analyze"` first, then `"live"` | OpenAlgo analyzer (paper) mode |

Read **lot size, tick size and freeze quantity from the broker** (`client.optionsymbol(...)` returns `lotsize`, `tick_size`, `freeze_qty`). Never hard-code them. NIFTY is 65 at the time of writing.

---

## 3. Daily timeline

| Time (IST) | Action |
|---|---|
| 09:00 | Startup checks (§4). Compute pivots (§5). Pick expiry (§6). Compute lots (§10). |
| 09:15 | Subscribe to the NIFTY spot LTP over WebSocket and start building 1-min bars (§7). |
| 09:30 | Read `spot930` = open of the 09:30 bar. Filter levels (§5.2). |
| 09:30 – 15:09 | At each 1-min bar close, check for a signal (§8). On the first signal, enter (§9). Stop scanning. |
| In trade | Manage the stop (§11). |
| 15:15:00 | Time exit if still in a position (§12). |
| 15:20 | Reconcile and verify flat. End-of-day report and Telegram summary (§14). Exit the script. |

---

## 4. Startup checks (09:00)
1. **Broker connection:** `client.ping()` / `client.funds()` must succeed. If not, alert on Telegram and retry every 30 s until 09:25. If still failing, do not trade today.
2. **Trading day:** today must be an NSE trading day (keep an NSE holiday list in the config). Skip special or short sessions such as Muhurat trading or any session that does not open at 09:15.
3. **Crash recovery:** load the state file (§13). If it says today's trade has already happened or is open, do not take a new trade. Resume managing the open position.
4. **Leftover positions:** check `client.positionbook()`. If there is an unexpected open NIFTY option position for this strategy, alert and do not open a new one.

---

## 5. Pivot levels

### 5.1 Previous session H, L, C
Use the **1-minute bars of the previous full trading session** of `NIFTY` / `NSE_INDEX`:
```python
df = client.history(symbol="NIFTY", exchange="NSE_INDEX", interval="1m",
                    start_date=prev_day, end_date=prev_day)   # "YYYY-MM-DD"
H = df.high.max(); L = df.low.min(); C = df.close.iloc[-1]    # close of the 15:29 bar
```
- **Use the last 1-min close, not the official daily close.** The backtest used the close of the last 1-min bar. NSE's official close is a 30-minute weighted average and can differ.
- **Which previous day:** find it by walking back from yesterday until `history` returns a full session (at least 300 bars, first bar at 09:15). This skips holidays, weekends and Muhurat or other short sessions.

### 5.2 Levels and the 09:30 filter
```
P  = (H + L + C) / 3
R1 = 2P − L          S1 = 2P − H
R2 = P + (H − L)     S2 = P − (H − L)
R3 = H + 2(P − L)    S3 = L − 2(H − P)
```
- `spot930` = the **open of the 09:30 1-min spot bar**, which is the first tick at or after 09:30:00. Confirm it against `history(... interval="1m")` after 09:31.
- **Active levels:** all levels where |level − spot930| > 100.
  - **Upper levels:** active levels > spot930.
  - **Lower levels:** active levels < spot930.
- **No levels:** if no active level remains on either side, there is no trade today.

---

## 6. Expiry and contract
- **Expiries:** `client.expiry(symbol="NIFTY", exchange="NFO", instrumenttype="options")` returns dates as `DD-MMM-YY`.
- **Which expiry:** pick the **first expiry ≥ today**. Expiry day itself is traded.
- **Date format:** convert to `DDMMMYY` (remove the hyphens, e.g. `25-NOV-26` → `25NOV26`).
- **Option symbol:** `f"NIFTY{expiry}{strike}{'CE'|'PE'}"`, e.g. `NIFTY25NOV2626150CE`, on exchange `NFO`.
- **Compute the strike yourself (§8).** Do not use OpenAlgo's `offset="ATM"`. OpenAlgo picks ATM from its own underlying price, which may be the future, while the strategy defines ATM from the spot.

---

## 7. Market data: 1-min spot bars
- Subscribe with `client.subscribe_ltp([{"exchange": "NSE_INDEX", "symbol": "NIFTY"}], on_data_received=cb)`.
- **Building bars:** group ticks into 1-minute bars by exchange timestamp (bar label = minute start). Each bar has an open (first tick), high, low and close (last tick before the minute ends).
- **Closing a bar:** a bar is complete when the first tick of the next minute arrives, or at hh:mm:00 + 1 s, whichever comes first.
- **Gaps and reconnects:** the SDK reconnects automatically but does not replay missed ticks. After any disconnect, or when a minute has no ticks, rebuild the affected bars from `client.history(symbol="NIFTY", exchange="NSE_INDEX", interval="1m", ...)`.
- **History as fallback:** if the WebSocket is unavailable, call `history` at each minute + 2 s and use the last completed bar. Check that its timestamp is the expected minute, and retry if not.
- **Option prices:** also subscribe to the traded option's LTP once it is known (§9) for stop management.

---

## 8. Entry signal
Evaluate **each completed 1-min spot bar** from the 09:30 bar through the 15:09 bar:
```
up = [lvl for lvl in upper if bar.high >= lvl]
dn = [lvl for lvl in lower if bar.low  <= lvl]
if up and dn:                       # both touched in one bar
    keep the side whose level is nearer to bar.open
if up: side = "CE", level = min(up)
elif dn: side = "PE", level = max(dn)
```
- **First signal only:** only the **first** signal of the day counts. After it, stop scanning, even if the entry is cancelled.
- **Strike** = `round(bar.close / 50) * 50`, where `bar` is the signal bar's spot close.
- **No signal by the end of the 15:09 bar:** no trade today.

**Timing:** the backtest enters at the open of the bar after the signal bar. Live, that means placing the order **immediately after the signal bar closes** (within 1–2 s of hh:mm:00). Do not enter in the middle of a bar when the level is first touched, because the backtest results assume bar-close entries.

---

## 9. Entry order
1. **Contract details:** build the symbol (§6). Call `client.optionsymbol(...)` or `client.quotes(symbol=sym, exchange="NFO")` once to confirm the contract exists and to get `lotsize`, `tick_size` and `freeze_qty`.
2. **LTP:** read it from the option quote or the WebSocket LTP.
3. **Limit price:** `limit = round_to_tick(LTP + max(5, 0.05 * LTP))`, using tick size 0.05.
4. **Quantity:** `qty = lots * lotsize` (§10). If `qty > freeze_qty`, use `client.splitorder(...)` with `splitsize ≤ freeze_qty`.
5. **Place the order:**
   ```python
   r = client.placeorder(strategy=STRATEGY, symbol=sym, exchange="NFO", action="BUY",
                         price_type="LIMIT", product="MIS", quantity=qty, price=limit)
   ```
6. **Wait for the fill:** wait up to **60 s**, watching `client.subscribe_orders(...)` updates or polling `client.orderstatus(order_id=..., strategy=STRATEGY)` every 2 s.
   - **Fully filled:** E = `average_price` of the fill. Go to §11.
   - **Not filled after 60 s:** call `cancelorder`. **No trade today.** Do not chase and do not re-enter.
   - **Partly filled at 60 s:** cancel the rest and manage the filled quantity as the position.
   - **Rejected:** alert on Telegram. No trade today.
7. **Unclear response:** a successful API response means the order was *accepted*, not filled. On a timeout or HTTP 502, **do not resend blindly**. Check `orderbook()` / `positionbook()` first, because the order may already be placed.
8. **Save state** (§13) right after placing and right after the fill.

Why this order type: a limit at LTP + 5 filled about 99% of backtest signals at the same price as a market order, and it guards against bad fills. Tighter limits, limits below LTP, or waiting longer missed the best trades. Each extra point of slippage costs about ₹35k over 7 years.

---

## 10. Position sizing
```
capital = available funds (client.funds()) or a fixed configured capital
lots    = clamp(floor(capital / 100000), 1, MAX_LOTS)
qty     = lots * lotsize
```
- **1 lot per ₹1,00,000.** Each lot risks about 30 × 65 ≈ ₹1,950 + costs, about 2% of capital.
- **Adding lots:** only add a lot when the account reaches the next full lakh. Recompute once a day before the open, never during a trade.
- **Hard limits:** never risk more than 3–4% per trade. Never size by premium (e.g. "90% of capital"); that blew up in testing.
- **Premium check:** premium × qty should be well under the available funds. Typically 4–8% of capital is used.

---

## 11. Stop management (in trade)

### 11.1 Stop order at the broker
**Right after the fill**, place a protective **SL (stop-limit) SELL** order so the stop exists even if the script dies:
```python
stop = E - 30
client.placeorder(strategy=STRATEGY, symbol=sym, exchange="NFO", action="SELL",
                  price_type="SL", product="MIS", quantity=filled_qty,
                  trigger_price=round_to_tick(stop),
                  price=round_to_tick(stop - SL_LIMIT_BUFFER))
```
- **Order type:** use SL, not SL-M. Stop-market orders are often blocked for options.
- **Limit buffer:** `SL_LIMIT_BUFFER` (e.g. max(5, 10% of the stop)) gives the limit room to fill after the trigger.

### 11.2 One-time stop move
- **Watching the price:** watch the option LTP over the WebSocket. Track `max_px` = the highest LTP since entry.
- **Trigger:** the first time `max_px ≥ E + 40`, **modify** the SL order **once** to trigger E + 10, limit E + 10 − buffer. Use `client.modifyorder(...)` and send all fields, since partial modify is not supported.
- **After the move:** never move the stop again. **No trailing.**
- **Backtest difference:** the backtest moved the stop on the 1-min bar high; live uses the tick LTP, which is the same information arriving sooner.

### 11.3 Stop-order failure handling
- **Triggered but not filled** (status still open after triggering, because the price gapped through the limit): modify the limit down to LTP − buffer. If it is still unfilled after 10 s, sell at MARKET.
- **Stop order rejected or cancelled while in a position:** immediately re-place it. If that fails, exit at MARKET and alert.
- **After a fill:** when the SL order fills, record the exit and go to the end-of-day steps. The day is done.

### 11.4 What not to add
- **No profit target and no partial booking.** Booking half at 2× cost ₹36k compared with holding both lots.
- **No trailing stop.** Tight or ATR trails lost money in testing.
- **No pause rule after losing streaks.** Losses do not cluster.

---

## 12. Time exit (15:15:00)
If a position is still open at **15:15:00**:
1. **Cancel the SL order.** Confirm it is cancelled. If it filled meanwhile, you are already flat; stop here.
2. **Sell the full open quantity** with a marketable LIMIT at `LTP − max(2, 2% of LTP)`. If it is not filled in 15 s, sell at MARKET.
3. **Confirm flat** with `client.openposition(strategy=STRATEGY, symbol=sym, exchange="NFO", product="MIS")`, which should return quantity 0.

- **Broker square-off:** MIS positions are auto-squared off by the broker later. That is the backstop, not the plan.
- **Never call `closeposition` or `cancelallorder`.** In OpenAlgo they act on the **whole account**, not just this strategy. Only use them for a manual emergency flatten.

---

## 13. State and crash recovery
Persist a small JSON state file (e.g. `state/YYYY-MM-DD.json`) after every change:
```json
{"date":"2026-11-23","levels":{...},"spot930":26105.2,"active_upper":[...],"active_lower":[...],
 "signal":{"ts":"10:42","side":"CE","level":"R1","strike":26150},
 "symbol":"NIFTY25NOV2626150CE","lots":1,"qty":65,
 "entry_order_id":"...","entry_price":118.4,"filled_qty":65,
 "sl_order_id":"...","stop":88.4,"stop_moved":false,"max_px":121.0,
 "exit_order_id":null,"exit_price":null,"status":"in_trade"}
```
On restart:
1. **Load state.** Reconcile it with `orderbook()`, `tradebook()` and `positionbook()`.
2. **Position open, no working SL order:** place the SL immediately at the saved stop.
3. **Already flat:** mark the day done.
4. **Never take a second trade on the same day.**

---

## 14. Logging, alerts and reporting
- **Logging:** log every decision with a timestamp: levels, spot930, active levels, signal, LTP, limit, order ids, fills, stop changes and exit.
- **Telegram alerts** with `client.telegram(username=..., message=...)`:
  - startup OK / failed
  - levels at 09:30
  - signal
  - entry filled or cancelled
  - stop moved
  - exit and P&L
  - any error
- **Daily trade journal:** append to a CSV with the columns date, side, level, strike, signal_ts, LTP_at_signal, limit, entry_ts, entry, exit_ts, exit, reason, qty, gross, charges, net, slippage_vs_LTP.
- **Weekly backtest check:** run `python pivot_backtest.py <date> nifty step` for each traded day and compare the signal, strike, entry and exit with the live trade. Any difference beyond small slippage is a bug.

---

## 15. Rollout plan
1. **Paper trading:** run in **OpenAlgo analyzer (sandbox) mode** for at least 2–4 weeks (`client.analyzertoggle(mode=True)`, or the UI toggle). Every signal must match the backtest for the same day.
2. **Go live with 1 lot,** regardless of capital, for at least 1–2 months. Track the average slippage of fills against the LTP at the signal.
3. **Scale up:** only then size up to 1 lot per ₹1 lakh.
4. **Pause and review if:** live drawdown exceeds about −25% of capital (the backtest max was −22%), or average entry slippage exceeds 1.5 points.

---

## 16. Costs to expect per round trip
| Item | Rate |
|---|---|
| Brokerage | ₹20 per order |
| STT | 0.1% of the sell premium |
| Exchange charge | 0.03503% of turnover |
| SEBI fee | ₹10 per crore |
| Stamp duty | 0.003% of the buy premium |
| GST | 18% on brokerage + exchange + SEBI |

About ₹60 per 1-lot round trip.

---

## 17. Expected performance (backtest, 1 lot, ₹1L, Nov 2019 – Nov 2026)
| Metric | Value |
|---|---|
| Trades | 539 (about 77 a year, about 1 every 3 trading days) |
| Net | +₹1,28,387 (+128%), CAGR 12.4% |
| Max drawdown | −₹34,576 (−22%) |
| Longest stretch without a new high | about 2 years |
| Win rate / profit factor | 44% / 1.27 |
| Average win / average loss | ₹2,572 / −₹1,593 |
| Expectancy | ₹238 per trade |
| Profit sources | 250 time exits (+₹4.61L), 96 moved-stop exits (+₹0.56L), 193 initial-stop exits (−₹3.88L) |

**What to expect live:**
- **About 56% of trades lose.** Runs of up to 9 losses in a row happened in the backtest.
- **A few trend days carry the year,** so never skip signals and never cut a trade before 15:15 by hand.
- **Results will probably be worse than the backtest:**
  - The +40 → +10 stop rule was chosen on the same data.
  - Real fills include the bid/ask spread.
  - Lot size and costs change over time.

---

## 18. Pseudocode
```text
startup_checks()
H, L, C   = prev_full_session_hlc()
levels    = pivots(H, L, C)
expiry    = nearest_expiry()
lots      = size_from_capital()
state     = load_or_init_state()
start_spot_bar_builder()

wait_until(09:31)                          # 09:30 bar has closed
spot930   = bar(09:30).open
upper, lower = filter(levels, spot930, 100)

for bar in completed_bars(from=09:30, to=15:09):
    sig = check_signal(bar, upper, lower)
    if sig:
        strike = round(bar.close / 50) * 50
        sym    = build_symbol(expiry, strike, sig.side)
        entry  = place_limit_buy(sym, ltp(sym) + max(5, 5%), qty, timeout=60s)
        if entry.filled:
            manage_trade(entry)            # SL order, one stop move at +40, exit 15:15
        break                              # one signal per day, filled or not

end_of_day_reconcile_and_report()
```

---

## 19. Research references (in this repo)
| File | Purpose |
|---|---|
| `pivot_backtest.py` | Single-day simulation and chart (`STOP_MODE="step"`) |
| `backtest_all.py` | Full backtest (`python backtest_all.py nifty 100000 step`) |
| `optimize_stops.py`, `compare_step_stop.py` | Stop and trailing research |
| `compare_partial_exit.py` | Partial booking at 2× (rejected) |
| `position_sizing.py` | Risk-% sizing and Monte Carlo |
| `compare_entry_orders.py`, `compare_limit_wait.py` | Market vs limit orders, fill timeout |
| `test_loss_pause.py` | Losing-streak pause (rejected) |
