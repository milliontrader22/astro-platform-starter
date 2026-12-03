import os
import json, numpy as np
from prep import *
from basket import SYMS, agg
from randtest import NEW, Y
rows = json.load(open(os.path.join(os.path.dirname(__file__), "holdout_cands.json"))); base = rows[0]
cache = {}
def ev(p, fast, slow, htf, tf=15):
    if tf not in cache: cache[tf] = ([TF(s, tf) for s in SYMS], [TF(s, tf) for s in NEW])
    A, B = cache[tf]
    ra = [d.run(p, fast, slow, htf)[:2] for d in A]; rb = [d.run(p, fast, slow, htf)[:2] for d in B]
    a = agg(ra, T0, TE); b = agg(rb, T0, TE); yrs = [agg(ra + rb, x, y)["avgR"] for x, y, _ in Y]
    return a, b, yrs
def line(tag, p, f=None, s=None, h=None, tf=15):
    a, b, yrs = ev(p, f or base["fast"], s or base["slow"], base["htf"] if h is None else h, tf)
    print(f"{tag:28s} A={a['avgR']:+.3f} ({a['perday']:.1f}/d) B={b['avgR']:+.3f} ({b['perday']:.1f}/d) | años " + " ".join(f"{x:+.3f}" for x in yrs))
p0 = np.array(base["p"])
line("BASE #0", p0)
grid = dict(mode=[0, 1, 2], trendPat=[0, 1], revPat=[0, 1, 2], slope=[1, 3, 5, 10], maxChase=[0.5, 1, 1.5, 3], stretch=[1, 1.5, 2, 3],
            engBody=[0, 0.3, 0.5, 0.8], slBuf=[0, 0.1, 0.3], minSl=[1.5, 2, 2.5, 3, 4], maxSl=[3, 4, 5, 8], rr=[2, 3, 4, 5, 6],
            atrMin=[0.01, 0.05, 0.1, 0.2], atrMax=[0.5, 1, 2], maxFeeR=[0.1, 0.15, 0.2, 0.3, 0.5], gap=[0, 3, 10], timeStop=[0, 48, 96, 200])
for k, vals in grid.items():
    for v in vals:
        if p0[P[k]] == v: continue
        p = p0.copy(); p[P[k]] = v; line(f"{k}={v}", p)
for f, s in [(5, 55), (9, 55), (12, 55), (8, 34), (8, 50), (8, 89), (9, 21)]:
    line(f"ema {f}/{s}", p0, f, s)
print("--- multi-timeframe: filtro de sesgo HTF (EMA9/21 del marco superior) ---")
for h in [60, 240, 1440]:
    for hm in [1, 2]:
        p = p0.copy(); p[P["htfMode"]] = hm; line(f"htf={h} modo={'a favor' if hm==1 else 'en contra'}", p, h=h)
print("--- mismo set en otros timeframes ---")
for tf in [5, 30, 60]:
    line(f"tf={tf}", p0, tf=tf)
