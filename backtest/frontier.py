import json, sys, numpy as np
out = json.load(open(sys.argv[1]))
bins = [0, 0.5, 1, 2, 3, 5, 8, 100]
print("trades/dia | combos | mejor avgR (train y val >0) | mejor avgR full | % combos con full>0")
for a, b in zip(bins[:-1], bins[1:]):
    rows = [r for r in out if a <= r["full"]["perday"] < b and r["full"]["n"] > 100]
    if not rows: continue
    ok = [r for r in rows if r["tr"]["sumR"] > 0 and r["va"]["sumR"] > 0]
    print(f"{a:>4}-{b:<4} | {len(rows):6d} | {max([r['full']['avgR'] for r in ok], default=float('nan')):+.3f} | {max(r['full']['avgR'] for r in rows):+.3f} | {100*np.mean([r['full']['sumR']>0 for r in rows]):.1f}%")
