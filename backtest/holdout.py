import os
import json, sys, numpy as np
from prep import *
from basket import SYMS, agg
out = [r for f in sys.argv[1:] for r in json.load(open(f))]
cand = [r for r in out if r["tr"]["avgR"] > 0 and r["va"]["avgR"] > 0 and r["tr"]["n"] > 100 and r["tr"]["perday"] >= 5 and r["va"]["perday"] >= 5]
print(len(cand), "candidatos")
names = {v: k for k, v in P.items()}
cache = {}
rows = []
for r in cand:
    tf = r["tf"]
    if tf not in cache: cache[tf] = [TF(s, tf) for s in SYMS]
    runs = [d.run(np.array(r["p"]), r["fast"], r["slow"], r["htf"])[:2] for d in cache[tf]]
    ho = agg(runs, TV, TE); r["ho"] = ho; rows.append(r)
rows.sort(key=lambda r: -r["ho"]["avgR"])
pos = sum(r["ho"]["avgR"] > 0 for r in rows)
print(f"holdout positivos: {pos}/{len(rows)}")
for i, r in enumerate(rows):
    p = r["p"]
    print(f"#{i} tf={r['tf']} ema={r['fast']}/{r['slow']} htf={r['htf']} | TR avgR={r['tr']['avgR']:+.3f} {r['tr']['perday']:.1f}/d | VA {r['va']['avgR']:+.3f} | HO avgR={r['ho']['avgR']:+.3f} sumR={r['ho']['sumR']:+.0f} {r['ho']['perday']:.1f}/d wr={r['ho']['wr']:.2f} pf={r['ho']['pf']:.2f} symsPos={r['ho']['symsPos']}")
    print("     ", {k: p[v] for k, v in P.items() if k not in ('feeIn','feeOut','warm')})
json.dump(rows, open(os.path.join(os.path.dirname(__file__), "holdout_cands.json"), "w"))
