import sys, json, numpy as np
from multiprocessing import Pool
from prep import *
if __name__ == "__main__":
    SYM = sys.argv[1]; N = int(sys.argv[2]); OUT = sys.argv[3]; TFS = [int(x) for x in sys.argv[4].split(",")]

def sample(rng, tf):
    p = default_p()
    fast = int(rng.choice([5, 8, 9, 12, 13, 20])); slow = int(rng.choice([21, 34, 50, 55, 89, 100, 200]))
    if slow <= fast: slow = fast * 3
    htfs = [h for h in [15, 60, 240, 1440] if h > tf] + [0]
    htf = int(rng.choice(htfs))
    v = dict(mode=rng.integers(0, 3), trendPat=rng.integers(0, 2), revPat=rng.integers(0, 3), slope=rng.choice([1, 3, 5, 10]),
             maxChase=rng.choice([0.5, 1, 1.5, 3]), stretch=rng.choice([0.5, 1, 1.5, 2, 3]), engBody=rng.choice([0, 0.3, 0.5, 0.8]),
             pinWick=rng.choice([0.5, 0.6, 0.7]), pinOpp=rng.choice([0.1, 0.2, 0.3]), slBuf=rng.choice([0, 0.1, 0.3, 0.5]),
             minSl=rng.choice([0.5, 1, 1.5, 2, 3]), maxSl=rng.choice([3, 5, 8]), rr=rng.choice([0.5, 0.75, 1, 1.5, 2, 3, 4]),
             atrMin=rng.choice([0.01, 0.05, 0.1]), atrMax=rng.choice([0.5, 1, 2]), giant=rng.choice([3, 5, 100]),
             gap=rng.choice([0, 3, 10]), maxFeeR=rng.choice([0.1, 0.15, 0.2, 0.3, 0.5]),
             htfMode=rng.integers(0, 3) if htf else 0, dirMode=rng.choice([0, 0, 1, 2]), timeStop=rng.choice([0, 0, 12, 48, 200]))
    if v["sessS"] if "sessS" in v else False: pass
    if rng.random() < 0.3:
        s = int(rng.choice([0, 6, 7, 8, 12, 13, 14])); e = int(rng.choice([12, 16, 17, 20, 21, 22]))
        v["sessS"], v["sessE"] = s, e
    for k, x in v.items(): p[P[k]] = x
    p[P["warm"]] = max(slow * 3, 100)
    return p, fast, slow, htf

def work(args):
    tf, seed, n = args
    rng = np.random.default_rng(seed)
    d = TF(sys.argv[1], tf); res = []
    for _ in range(n):
        p, f, s, htf = sample(rng, tf)
        et, rs, dr = d.run(p, f, s, htf)
        a = stats(et, rs, T0, TS); b = stats(et, rs, TS, TV); full = stats(et, rs, T0, TV)
        res.append(dict(tf=tf, fast=f, slow=s, htf=htf, p=p.tolist(), tr=a, va=b, full=full))
    return res

if __name__ == "__main__":
    jobs = [(tf, 1000 * tf + k, N) for tf in TFS for k in range(4)]
    with Pool(4) as pool:
        out = [r for chunk in pool.map(work, jobs) for r in chunk]
    json.dump(out, open(OUT, "w"))
    import collections
    for tf in TFS:
        rows = [r for r in out if r["tf"] == tf]
        ok = [r for r in rows if r["tr"]["sumR"] > 0 and r["va"]["sumR"] > 0]
        ok5 = [r for r in ok if r["full"]["perday"] >= 5]
        best = max(rows, key=lambda r: r["full"]["avgR"] if r["full"]["n"] > 200 else -9)
        print(f"tf={tf}: {len(rows)} combos, rentables train+val={len(ok)}, de ellas >=5/dia={len(ok5)}, max trades/dia={max(r['full']['perday'] for r in rows):.1f}, mejor avgR(n>200)={best['full']['avgR']:+.3f} ({best['full']['perday']:.2f}/dia)")
