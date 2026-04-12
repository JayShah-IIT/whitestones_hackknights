import json, math

snaps = json.load(open('portfolio_snapshots.json'))
orders = json.load(open('orders_log.json'))

# Extract NAV series
values = [s['total_value'] for s in snaps]
cash = [s['cash'] for s in snaps]
invested = [v - c for v, c in zip(values, cash)]

# Log returns
log_rets = [math.log(values[i]/values[i-1]) for i in range(1, len(values)) if values[i-1] > 0]
mu = sum(log_rets)/len(log_rets)
sigma = math.sqrt(sum((r-mu)**2 for r in log_rets)/len(log_rets))
sharpe = mu/sigma if sigma > 0 else 0

print(f"=== SHARPE DIAGNOSIS ===")
print(f"Sharpe: {sharpe:.4f}")
print(f"Mean tick return: {mu*100:.6f}%")
print(f"Std tick return:  {sigma*100:.6f}%")
print(f"")
print(f"=== PORTFOLIO COMPOSITION ===")
for tick_idx in [0, 5, 10, 50, 100, 200, 300, 389]:
    s = snaps[tick_idx]
    pct_invested = (1 - s['cash']/s['total_value'])*100
    n_holdings = len(s['holdings'])
    print(f"Tick {tick_idx:3d}: NAV ${s['total_value']:>12,.0f} | Cash ${s['cash']:>12,.0f} | "
          f"Invested {pct_invested:5.1f}% | Holdings {n_holdings}")

print(f"\n=== RETURN DISTRIBUTION ===")
positive = sum(1 for r in log_rets if r > 0)
negative = sum(1 for r in log_rets if r < 0)
zero = sum(1 for r in log_rets if r == 0)
print(f"Positive ticks: {positive}/{len(log_rets)}")
print(f"Negative ticks: {negative}/{len(log_rets)}")
print(f"Best tick:  {max(log_rets)*100:+.4f}%")
print(f"Worst tick: {min(log_rets)*100:+.4f}%")

# Check where the big moves are
print(f"\n=== LARGEST MOVES (top 10) ===")
indexed = [(i+1, r) for i, r in enumerate(log_rets)]
indexed.sort(key=lambda x: abs(x[1]), reverse=True)
for tick, r in indexed[:10]:
    print(f"Tick {tick:3d}: {r*100:+.4f}%")

# Cumulative PnL at key points
print(f"\n=== PnL TRAJECTORY ===")
for tick_idx in [10, 50, 100, 150, 200, 250, 300, 350, 389]:
    pnl = values[tick_idx] - values[0]
    print(f"Tick {tick_idx:3d}: PnL ${pnl:>+12,.0f}")
