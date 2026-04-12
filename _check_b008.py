import json
snaps = json.load(open('portfolio_snapshots.json'))

# Check B008 at key ticks
for tick_idx in [5, 6, 10, 50, 100, 200, 278, 279, 280, 281]:
    s = [s for s in snaps if s['tick_index'] == tick_idx]
    if s:
        s = s[0]
        holdings = s['holdings']
        b008_qty = 0
        if isinstance(holdings, dict):
            b008_qty = holdings.get('B008', {}).get('qty', 0) if isinstance(holdings.get('B008'), dict) else holdings.get('B008', 0)
        elif isinstance(holdings, list):
            for h in holdings:
                if isinstance(h, dict) and h.get('ticker') == 'B008':
                    b008_qty = h.get('qty', 0)
                elif isinstance(h, str) and h == 'B008':
                    b008_qty = 1  # just count as held
        print(f"Tick {tick_idx}: B008 qty = {b008_qty}, holdings type = {type(holdings).__name__}")
