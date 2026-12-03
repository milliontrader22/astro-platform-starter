import numpy as np, pandas as pd
from engine import *

class TF:
    def __init__(self, sym, tf, t1=None):
        if t1 is None: t1 = load1m(sym)
        self.raw = t1
        self.tf = tf
        self.t, self.o, self.h, self.l, self.c = resample(*t1, tf)
        dt = pd.to_datetime(self.t, unit="s")
        self.dow = dt.dayofweek.values.astype(np.int64); self.hr = dt.hour.values.astype(np.int64)
        self.at = atr(self.h, self.l, self.c, 14)
        self._ema = {}; self._hb = {}
        self.zero = np.zeros(len(self.t), np.int8)
    def ema(self, n):
        if n not in self._ema: self._ema[n] = ema(self.c, n)
        return self._ema[n]
    def hb(self, htf, f=9, s=21):
        if htf == 0: return self.zero
        k = (htf, f, s)
        if k not in self._hb: self._hb[k] = htf_bias(self.t, self.tf, htf, *self.raw, f, s)
        return self._hb[k]
    def run(self, p, fast, slow, htf):
        return run(self.t, self.o, self.h, self.l, self.c, self.dow, self.hr, self.ema(fast), self.ema(slow), self.at, self.hb(htf), p)

def default_p():
    p = np.zeros(NP)
    vals = dict(mode=2, trendPat=0, revPat=0, slope=3, maxChase=1.0, stretch=1.0, engBody=0.3, pinWick=0.6, pinOpp=0.2,
                slBuf=0.1, minSl=0.5, maxSl=3.0, rr=1.0, atrMin=0.01, atrMax=0.5, giant=3.0, gap=3, sessS=0, sessE=0,
                maxFeeR=0.5, htfMode=0, dirMode=0, feeIn=0.0006, feeOut=0.0006, timeStop=0, warm=100)
    for k, v in vals.items(): p[P[k]] = v
    return p

T0 = int(pd.Timestamp("2024-01-01").timestamp()); TS = int(pd.Timestamp("2025-07-01").timestamp())
TV = int(pd.Timestamp("2026-03-01").timestamp()); TE = int(pd.Timestamp("2026-12-01").timestamp())
