import os
import json, numpy as np, pandas as pd
from prep import *
from basket import SYMS
from randtest import NEW
ALL = SYMS + NEW
rows = json.load(open(os.path.join(os.path.dirname(__file__), "holdout_cands.json"))); base = rows[0]
ds = {s: TF(s, 15) for s in ALL}
def report(tag, p, htf):
    tr = []
    for s, d in ds.items():
        et, rs, dr, xt = d.run(p, base["fast"], base["slow"], htf)
        tr.append(pd.DataFrame(dict(sym=s, et=et, xt=xt, r=rs)))
    df = pd.concat(tr); df = df[df.et >= T0]
    days = (TE - T0) / 86400
    df = df.sort_values("xt"); eq = df.r.cumsum().values; dd = (np.maximum.accumulate(np.r_[0, eq])[1:] - eq).max()
    # max concurrent positions
    ev = np.r_[np.c_[df.et.values, np.ones(len(df))], np.c_[df.xt.values, -np.ones(len(df))]]; ev = ev[np.lexsort((ev[:, 1], ev[:, 0]))]
    conc = np.cumsum(ev[:, 1]).max()
    st = 0; mx = 0
    for r in df.r.values:
        st = st + 1 if r < 0 else 0; mx = max(mx, st)
    m = df.assign(mes=pd.to_datetime(df.xt, unit="s").dt.to_period("M")).groupby("mes").r.sum()
    q = df.assign(q=pd.to_datetime(df.xt, unit="s").dt.to_period("Q")).groupby("q").r.agg(["sum", "count", "mean"])
    daily = pd.to_datetime(df.et, unit="s").dt.floor("D").value_counts().reindex(pd.date_range("2024-01-01", "2026-11-30"), fill_value=0)
    print(f"\n===== {tag} =====")
    print(f"operaciones={len(df)}  por día={len(df)/days:.2f} (mediana diaria {daily.median():.0f}, días con <5: {100*(daily<5).mean():.0f}%, días sin operaciones: {(daily==0).sum()})")
    print(f"acierto={100*(df.r>0).mean():.1f}%  avgR neto={df.r.mean():+.3f}  total={df.r.sum():+.0f} R  PF={df.r[df.r>0].sum()/-df.r[df.r<0].sum():.2f}")
    print(f"max drawdown={dd:.0f} R  racha perdedora máx={mx}  posiciones simultáneas máx={conc:.0f}")
    print(f"meses positivos: {(m>0).sum()}/{len(m)}   peor mes: {m.min():+.0f} R   mejor mes: {m.max():+.0f} R")
    print("por trimestre (R total / nº / avgR):", " ".join(f"{str(i)}:{r['sum']:+.0f}/{r['count']:.0f}/{r['mean']:+.3f}" for i, r in q.iterrows()))
    return df
p0 = np.array(base["p"])
report("Config A: 15m, solo cortos, sin filtro HTF (27 monedas)", p0, 0)
p1 = p0.copy(); p1[P["htfMode"]] = 1
df = report("Config B (multi-timeframe): 15m + sesgo 1h a favor (27 monedas)", p1, 60)
df.to_csv(os.path.join(os.path.dirname(__file__), "trades_configB.csv"), index=False)
