# i want to backtest option buying strategy where we look at the underlying nifty
# and we calculate pivot points using the previous day's high, low, and close. '
# 'The strategy involves buying at-the-money (ATM) options based on the spot price's interaction with these pivot levels.
# Before the open: 
# calculate P, R1-R3 and S1-S3 from yesterday's high, low and close.
# At 9:30 AM: ignore any level within 100 points of the spot price.
# Spot rises into a level → buy the ATM Call. 
# Spot falls into a level → buy the ATM Put.
# Order: nearest expiry, limit at premium + 30 so it fills at once.

# EXIT
# Stop loss: 30 points below the entry premium.
# No fixed target. Once up 30 points, trail the stop 30 points below the highest premium.
# Exit when the stop is hit, or at 3:15 PM.
# One trade a day. 

# backtest this strategy on 1 day and provde the result and plot the candle 
# with pivot ,entry and exits marked.