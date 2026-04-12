import json

f = json.load(open('fundamentals.json'))
fund_by_ticker = {s['ticker']: s for s in f}

# Score stocks: want low beta, high ESG, BUY rating, positive growth
scored = []
for s in f:
    score = 0
    score -= s['beta'] * 2
    score += s['esg_score'] / 10
    if s['analyst_rating'] == 'BUY': score += 1.5
    elif s['analyst_rating'] == 'HOLD': score += 0.5
    score += min(s['eps_growth_yoy'], 0.3) * 3
    score += s['dividend_yield'] * 10
    score -= s['debt_to_equity'] * 0.3
    scored.append((s['ticker'], score, s['beta'], s['sector']))

scored.sort(key=lambda x: x[1], reverse=True)
print("TOP 20 QUALITY STOCKS:")
for i, (t, sc, beta, sec) in enumerate(scored[:20]):
    print(f"  {i+1:2d}. {t:5s}  score={sc:+.2f}  beta={beta:.2f}  {sec}")

print("\nBOTTOM 10:")    
for t, sc, beta, sec in scored[-10:]:
    print(f"      {t:5s}  score={sc:+.2f}  beta={beta:.2f}  {sec}")

# Show BUY-rated stocks
buys = [s for s in f if s['analyst_rating'] == 'BUY']
print(f"\nBUY-RATED STOCKS ({len(buys)}):")
for s in sorted(buys, key=lambda x: x['beta']):
    print(f"  {s['ticker']:5s}  beta={s['beta']:.2f}  eps_g={s['eps_growth_yoy']:.1%}  sector={s['sector']}")

# Show avg beta
avg_beta = sum(s['beta'] for s in f) / len(f)
print(f"\nAvg beta across all tickers: {avg_beta:.2f}")
