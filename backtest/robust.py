import os
import json, numpy as np
from prep import *
from basket import SYMS, agg
NEW = "ATOMUSDT FILUSDT APTUSDT ARBUSDT OPUSDT INJUSDT UNIUSDT AAVEUSDT ETCUSDT XLMUSDT HBARUSDT TIAUSDT".split()
if __name__ == "__main__":
    rows = json.load(open(os.path.join(os.path.dirname(__file__), "holdout_cands.json")))
    A = [TF(s, 15) for s in SYMS]; B = [TF(s, 15) for s in NEW]
    Y = [(T0, int(pd.Timestamp("2025-01-01").timestamp()), "2024"), (int(pd.Timestamp("2025-01-01").timestamp()), int(pd.Timestamp("2026-01-01").timestamp()), "2025"), (int(pd.Timestamp("2026-01-01").timestamp()), TE, "2026")]
    def show(tag, runs):
        s = [agg(runs, a, b) for a, b, _ in Y]; f = agg(runs, T0, TE)
        print(f"  {tag:26s} total avgR={f['avgR']:+.3f} n={f['n']} {f['perday']:.1f}/d symsPos={f['symsPos']}/{len(runs)} | " + " ".join(f"{y}:{x['avgR']:+.3f}" for (_, _, y), x in zip(Y, s)))
    for idx in [0, 1, 3]:
        r = rows[idx]; print(f"\n== cand #{idx} tf={r['tf']} ema {r['fast']}/{r['slow']} htf {r['htf']}")
        for dm, nm in [(2, "solo cortos"), (1, "solo largos"), (0, "ambos")]:
            p = np.array(r["p"]); p[P["dirMode"]] = dm
            show(f"cesta A {nm}", [d.run(p, r["fast"], r["slow"], r["htf"])[:2] for d in A])
            show(f"cesta B (nueva) {nm}", [d.run(p, r["fast"], r["slow"], r["htf"])[:2] for d in B])
