import json, sys, numpy as np
from prep import *
out = json.load(open("../res_btc1.json"))
rows = [r for r in out if r["full"]["perday"] >= 3 and r["full"]["n"] > 300]
rng = np.random.default_rng(0); rows = [rows[i] for i in rng.choice(len(rows), min(300, len(rows)), replace=False)]
cache = {}
res = {0.0: [], 0.0002: [], 0.0006: []}
for r in rows:
    tf = r["tf"]
    if tf not in cache: cache[tf] = TF("BTCUSDT", tf)
    for fee in res:
        p = np.array(r["p"]); p[P["feeIn"]] = fee; p[P["feeOut"]] = fee; p[P["maxFeeR"]] = 99
        et, rs, _ = cache[tf].run(p, r["fast"], r["slow"], r["htf"])
        s = stats(et, rs, T0, TE); res[fee].append((s["avgR"], s["perday"]))
for fee, v in res.items():
    a = np.array(v)
    print(f"fee/lado={fee*100:.2f}%  avgR medio={a[:,0].mean():+.3f}  mejor={a[:,0].max():+.3f}  %>0={100*(a[:,0]>0).mean():.0f}%  trades/dia medio={a[:,1].mean():.1f}")
