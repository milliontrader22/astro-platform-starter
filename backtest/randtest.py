import os
import json, numpy as np, numba as nb
from prep import *
from basket import SYMS, agg
NEW = "ATOMUSDT FILUSDT APTUSDT ARBUSDT OPUSDT INJUSDT UNIUSDT AAVEUSDT ETCUSDT XLMUSDT HBARUSDT TIAUSDT".split()
_y = lambda s: int(pd.Timestamp(s).timestamp())
Y = [(T0, _y("2025-01-01"), "2024"), (_y("2025-01-01"), _y("2026-01-01"), "2025"), (_y("2026-01-01"), TE, "2026")]
@nb.njit(cache=True)
def rnd(t, h, l, c, at, prob, minSl, rr, fee, dirm, seed):
    np.random.seed(seed); n = len(c); et = np.empty(n, np.int64); rs = np.empty(n); k = 0; inT = False
    d = 0; E = SL = TP = D = 0.0; eI = 0
    for i in range(300, n):
        if inT and i > eI:
            hs = l[i] <= SL if d == 1 else h[i] >= SL; ht = h[i] >= TP if d == 1 else l[i] <= TP
            if hs or ht:
                ex = SL if hs else TP; rs[k] = d * (ex - E) / D - (E + ex) * fee / D; et[k] = t[eI]; k += 1; inT = False
        if not inT and np.random.random() < prob:
            d = dirm if dirm != 0 else (1 if np.random.random() < 0.5 else -1)
            E = c[i]; D = minSl * at[i]; SL = E - d * D; TP = E + d * D * rr; eI = i; inT = True
    return et[:k], rs[:k]
for nm, syms in [("A", SYMS), ("B", NEW)]:
    ds = [TF(s, 15) for s in syms]
    drift = [d.c[-1] / d.c[300] - 1 for d in ds]
    print(f"cesta {nm}: variación media de precio 2024-01→2026-11 = {100*np.mean(drift):+.0f}% (mediana {100*np.median(drift):+.0f}%), coins que bajaron: {sum(x<0 for x in drift)}/{len(ds)}")
    for dm, lab in [(-1, "cortos aleatorios"), (1, "largos aleatorios")]:
        vals = []
        for seed in range(5):
            runs = [rnd(d.t, d.h, d.l, d.c, d.at, 0.03, 3.0, 4.0, 0.0006, dm, seed * 100 + j) for j, d in enumerate(ds)]
            vals.append([agg(runs, a, b)["avgR"] for a, b, _ in Y] + [agg(runs, T0, TE)["avgR"]])
        v = np.mean(vals, 0)
        print(f"   {lab:18s} SL 3ATR RR4: total avgR={v[3]:+.3f} | 2024:{v[0]:+.3f} 2025:{v[1]:+.3f} 2026:{v[2]:+.3f}")
