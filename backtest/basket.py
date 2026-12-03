import sys, json, numpy as np
from multiprocessing import Pool
from prep import *
from search import sample
SYMS = "BTCUSDT ETHUSDT SOLUSDT BNBUSDT XRPUSDT DOGEUSDT ADAUSDT AVAXUSDT LINKUSDT LTCUSDT DOTUSDT BCHUSDT TRXUSDT NEARUSDT SUIUSDT".split()

def agg(runs, t0, t1):
    rs = np.concatenate([r[1][(r[0] >= t0) & (r[0] < t1)] for r in runs])
    if len(rs) == 0: return dict(n=0, perday=0, sumR=0, avgR=0, wr=0, pf=0)
    gl = -rs[rs < 0].sum()
    return dict(n=int(len(rs)), perday=len(rs) / ((t1 - t0) / 86400), sumR=float(rs.sum()), avgR=float(rs.mean()),
                wr=float((rs > 0).mean()), pf=float(rs[rs > 0].sum() / gl) if gl > 0 else 99,
                symsPos=int(sum((r[1][(r[0] >= t0) & (r[0] < t1)].sum() > 0) for r in runs)))

def work(args):
    tf, seed, n = args
    rng = np.random.default_rng(seed)
    ds = [TF(s, tf) for s in SYMS]
    for d in ds: d.raw = d.raw  # keep for htf
    res = []
    for _ in range(n):
        p, f, s, htf = sample(rng, tf)
        runs = [d.run(p, f, s, htf)[:2] for d in ds]
        res.append(dict(tf=tf, fast=f, slow=s, htf=htf, p=p.tolist(), tr=agg(runs, T0, TS), va=agg(runs, TS, TV)))
    return res

if __name__ == "__main__":
    N = int(sys.argv[1]); TFS = [int(x) for x in sys.argv[2].split(",")]; OUT = sys.argv[3]
    jobs = [(tf, int(sys.argv[4]) + 100 * tf + k, N) for tf in TFS for k in range(4)]
    with Pool(4) as pool:
        out = [r for c in pool.map(work, jobs) for r in c]
    json.dump(out, open(OUT, "w"))
    for tf in TFS:
        rows = [r for r in out if r["tf"] == tf]
        ok = [r for r in rows if r["tr"]["avgR"] > 0 and r["va"]["avgR"] > 0 and r["tr"]["n"] > 100]
        ok5 = [r for r in ok if r["tr"]["perday"] >= 5 and r["va"]["perday"] >= 5]
        print(f"tf={tf}: {len(rows)} combos | train+val >0: {len(ok)} | y >=5/dia: {len(ok5)}")
        for r in sorted(ok5, key=lambda r: -min(r["tr"]["avgR"], r["va"]["avgR"]))[:5]:
            print("   ", {k: round(v, 3) for k, v in r["tr"].items()}, "|", {k: round(v, 3) for k, v in r["va"].items()})
