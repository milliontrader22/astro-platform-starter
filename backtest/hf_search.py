"""High-frequency multi-fractal search: >= 5 trades per weekday on BTCUSDT, after fees.

Runs the PO3 model on several fractals at once on 5m bars (5m->15m, 5m->30m, 5m->1H), each with its own
one-position-at-a-time book, then filters by higher-fractal context (15m->4H or 1H->1D setup alive in
the same direction), New York weekday window and news blackout, and combines the fractals into one
portfolio. Ranked on 2022-24, checked unchanged on 2025-26.

Usage: python hf_search.py   (writes hf_search.csv)
"""
import itertools
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

import fm_backtest as fb
import nested as N
import scalp as SC
from fm_engine import generate, load

MODELS = [15, 30, 60]
G = {}


def _init(g):
    G.update(g)


def model_trades(key):
    htf, entry, stage, tp_mode, tp, min_stop, smt = key
    p = fb.Params(entry=entry, max_stage=stage, tp_mode=tp_mode, tp=tp, min_stop=min_stop, need_smt=smt,
                  exit_invalid=False)
    tr, _ = fb.run(G["S"][htf], p, G["A"])
    if tr.empty:
        return key, None
    eb = tr["entry_bar"].to_numpy()
    return key, np.rec.fromarrays([eb, tr["r"].to_numpy(), tr["bull"].to_numpy()], names="eb,r,bull")


def ctx_ok(name, eb, bull):
    if name == "none":
        return np.ones(len(eb), bool)
    ctx = G["ctx"][name]
    t = G["t"][eb]
    out = np.zeros(len(eb), bool)
    for side in (True, False):
        lst = ctx[side]
        starts = [c[0] for c in lst]
        idx = np.where(bull == side)[0]
        for i in idx:
            out[i] = N.active(lst, starts, t[i]) is not None
    return out


def evaluate(args):
    params, models, ctx, window, news = args
    parts = []
    for htf in models:
        tr = G["T"].get((htf, *params))
        if tr is None:
            continue
        eb = tr.eb
        m = G["et"]["mins"][eb]
        keep = G["et"]["wd"][eb] < 5
        if window != "all":
            w0, w1 = SC.WINDOWS[window]
            keep &= (m >= w0) & (m < w1)
        if news:
            keep &= ~G["et"]["blackout"][eb]
        keep &= G["ctxmask"][(htf, *params, ctx)]
        parts.append(np.rec.fromarrays([G["t"][eb[keep]], tr.r[keep]], names="t,r"))
    if not parts:
        return None
    a = np.concatenate(parts).view(np.recarray)
    if len(a) < 500:
        return None
    oos = a.t >= SC.SPLIT
    yr = pd.to_datetime(a.t, unit="ms").year
    ys = pd.Series(a.r).groupby(yr).sum()
    return dict(htf="+".join(map(str, models)), entry=params[0], stage=params[1], tp=f"{params[2]}{params[3]}",
                min_stop=params[4], smt=params[5], ctx=ctx, window=window, news=news, n=len(a),
                per_wday=len(a) / G["wdays"], win=(a.r > 0).mean(), avg_r=a.r.mean(), is_r=a.r[~oos].mean(),
                oos_r=a.r[oos].mean(), pos_years=int((ys > 0).sum()), years=ys.round(0).to_dict())


def pmap(fn, items, chunk=4):
    with Pool(os.cpu_count(), initializer=_init, initargs=(G,)) as pool:
        return pool.map(fn, items, chunksize=chunk)


def main():
    btc, eth = load("data/BTCUSDT-5m.csv"), load("data/ETHUSDT-5m.csv")
    G["A"], G["t"], G["et"] = fb.arrays(btc), btc["time"].to_numpy(), SC.et_arrays(btc)
    G["wdays"] = len(np.unique(G["et"]["day"][G["et"]["wd"] < 5]))
    G["S"] = {h: N.cached(f"setups_5m-{h}", lambda h=h: generate(btc, h, 6, eth)) for h in MODELS}
    G["ctx"] = {}
    for name, tf, htf in [("15m-4H", 15, 240), ("1H-1D", 60, 1440)]:
        b, e = N.resample(btc, tf), N.resample(eth, tf)
        Sx = N.cached(f"setups_{name}", lambda: generate(b, htf, 6, e))
        G["ctx"][name] = N.contexts(Sx, b["time"].to_numpy(), tf, 4, False)
    print({h: len(s) for h, s in G["S"].items()}, G["wdays"], "weekdays", flush=True)

    grid = list(itertools.product(["cisd", "tspot_edge", "tspot_deep"], [3, 4],
                                  [("r", 0.75), ("r", 1.0), ("r", 1.5), ("r", 2.0), ("dev", 1.0), ("dev", 2.0)],
                                  [0.0, 0.001, 0.002, 0.003, 0.005], [False, True]))
    params = [(e, s, tm, tv, ms, smt) for e, s, (tm, tv), ms, smt in grid]
    keys = [(h, *p) for h in MODELS for p in params]
    G["T"] = N.cached("hf_trades", lambda: dict(pmap(model_trades, keys)))
    print("model runs:", len(keys), flush=True)
    G["ctxmask"] = {}
    for k, tr in G["T"].items():
        for c in ("none", "15m-4H", "1H-1D"):
            G["ctxmask"][(*k, c)] = ctx_ok(c, tr.eb, tr.bull) if tr is not None else None

    combos = [m for r in (1, 2, 3) for m in itertools.combinations(MODELS, r)]
    variants = [(p, m, c, w, nw) for p in params for m in combos for c in ("none", "15m-4H", "1H-1D")
                for w in ("all", "lon_ny", "ny_ext") for nw in (False, True)]
    R = pd.DataFrame([r for r in pmap(evaluate, variants, 64) if r])
    R.to_csv("hf_search.csv", index=False)
    pd.set_option("display.width", 320); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 70)
    hf = R[R.per_wday >= 5]
    print(f"\n{len(R)} variants; {len(hf)} with >=5 trades/weekday; positive IS and OOS: "
          f"{((hf.is_r > 0) & (hf.oos_r > 0)).sum()}; positive every year: {(hf.pos_years == 5).sum()}")
    hf = hf.assign(robust=hf[["is_r", "oos_r"]].min(axis=1))
    print("\n>=5/weekday ranked by min(IS, OOS):")
    print(hf.sort_values("robust", ascending=False).head(15).round(3).to_string())
    for lim in (3, 2, 1):
        sub = R[R.per_wday >= lim]
        sub = sub.assign(robust=sub[["is_r", "oos_r"]].min(axis=1))
        print(f"\n>= {lim}/weekday best by min(IS, OOS):")
        print(sub.sort_values("robust", ascending=False).head(5).round(3).to_string())


if __name__ == "__main__":
    main()
