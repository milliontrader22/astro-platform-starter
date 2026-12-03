import os
import json, numpy as np, pandas as pd
from prep import *
from basket import SYMS
from randtest import NEW
base = json.load(open(os.path.join(os.path.dirname(__file__), "holdout_cands.json")))[0]
ds = [TF(s, 15) for s in SYMS + NEW]
p1 = np.array(base["p"]); p1[P["htfMode"]] = 1
# SL size in % of price
slp = []
for d in ds:
    et, rs, dr, xt = d.run(p1, base["fast"], base["slow"], 60)
    i = np.searchsorted(d.t, et); slp.append(3 * d.at[i] / d.c[i] * 100)
slp = np.concatenate(slp); print(f"SL medio = {slp.mean():.2f}% del precio (mediana {np.median(slp):.2f}%, p10 {np.percentile(slp,10):.2f}%) -> coste comisiones ~{0.12/np.median(slp):.2f} R")
for fee in [0.0006, 0.0008, 0.001, 0.0012]:
    p = p1.copy(); p[P["feeIn"]] = fee; p[P["feeOut"]] = fee
    rs = np.concatenate([d.run(p, base["fast"], base["slow"], 60)[1] for d in ds])
    print(f"coste por lado {fee*100:.2f}% (comisión 0.06% + desliz {fee*100-0.06:.2f}%): avgR={rs.mean():+.3f} total={rs.sum():+.0f} R")
