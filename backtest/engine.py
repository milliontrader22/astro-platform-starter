import numpy as np, numba as nb

import os
DATA = os.environ.get("BT_DATA", os.path.join(os.path.dirname(__file__), "data"))

def load1m(sym):
    z = np.load(f"{DATA}/{sym}_1m.npz")
    return z["t"], z["o"], z["h"], z["l"], z["c"]

def resample(t, o, h, l, c, tf):
    if tf == 1:
        return t.copy(), o.copy(), h.copy(), l.copy(), c.copy()
    b = t // (tf * 60)
    idx = np.flatnonzero(np.r_[True, b[1:] != b[:-1]])
    return (b[idx] * tf * 60, o[idx], np.maximum.reduceat(h, idx), np.minimum.reduceat(l, idx),
            c[np.r_[idx[1:] - 1, len(c) - 1]])

@nb.njit(cache=True)
def ema(x, n):
    out = np.empty_like(x); a = 2.0 / (n + 1); out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = a * x[i] + (1 - a) * out[i - 1]
    return out

@nb.njit(cache=True)
def atr(h, l, c, n):
    out = np.empty_like(c); tr0 = h[0] - l[0]; out[0] = tr0
    for i in range(1, len(c)):
        tr = max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1]))
        out[i] = (out[i - 1] * (n - 1) + tr) / n
    return out

def htf_bias(t, tf, htf, t1, o1, h1, l1, c1, f, s):
    """+1/-1 bias of the last CLOSED higher-timeframe bar for each ltf bar (no lookahead)."""
    T, O, H, L, C = resample(t1, o1, h1, l1, c1, htf)
    ef, es = ema(C, f), ema(C, s)
    bias = np.where(ef > es, 1, -1).astype(np.int8)
    close_ltf = t  # sin repintar: ultima vela HTF cerrada antes de abrir la vela actual (= request.security expr[1] + lookahead_on)
    close_htf = T + htf * 60
    k = np.searchsorted(close_htf, close_ltf, side="right") - 1
    out = np.zeros(len(t), np.int8)
    ok = k >= max(s, 1)
    out[ok] = bias[k[ok]]
    return out

# p indices
P = dict(mode=0, trendPat=1, revPat=2, slope=3, maxChase=4, stretch=5, engBody=6, pinWick=7, pinOpp=8,
         slBuf=9, minSl=10, maxSl=11, rr=12, atrMin=13, atrMax=14, giant=15, gap=16, sessS=17, sessE=18,
         maxFeeR=19, htfMode=20, dirMode=21, feeIn=22, feeOut=23, timeStop=24, warm=25)
NP = 26

@nb.njit(cache=True)
def run(t, o, h, l, c, dow, hr, ef, es, at, hb, p):
    n = len(c)
    mode = int(p[0]); trendPat = int(p[1]); revPat = int(p[2]); slope = int(p[3])
    maxChase = p[4]; stretch = p[5]; engBody = p[6]; pinWick = p[7]; pinOpp = p[8]
    slBuf = p[9]; minSl = p[10]; maxSl = p[11]; rr = p[12]; atrMin = p[13]; atrMax = p[14]
    giant = p[15]; gap = int(p[16]); sS = int(p[17]); sE = int(p[18]); maxFeeR = p[19]
    htfMode = int(p[20]); dirMode = int(p[21]); fi = p[22]; fo = p[23]; tstop = int(p[24]); warm = int(p[25])
    ent_t = np.empty(n // 2 + 1, np.int64); ext_t = np.empty(n // 2 + 1, np.int64); rs = np.empty(n // 2 + 1); dirs = np.empty(n // 2 + 1, np.int8)
    nt = 0
    inT = False; d = 0; E = 0.0; SL = 0.0; TP = 0.0; D = 0.0; eI = 0; last = -100000
    for i in range(max(warm, slope + 2), n):
        if inT and i > eI:
            if d == 1:
                hs = l[i] <= SL; ht = h[i] >= TP
            else:
                hs = h[i] >= SL; ht = l[i] <= TP
            ex = 0.0; done = False
            if hs:
                ex = SL; done = True
            elif ht:
                ex = TP; done = True
            elif tstop > 0 and i - eI >= tstop:
                ex = c[i]; done = True
            if done:
                r = d * (ex - E) / D - (E * fi + ex * fo) / D
                ent_t[nt] = t[eI]; ext_t[nt] = t[i]; rs[nt] = r; dirs[nt] = d; nt += 1
                inT = False
        if inT:
            continue
        A = at[i]
        if A <= 0:
            continue
        if i - last <= gap:
            continue
        ap = A / c[i] * 100
        if ap < atrMin or ap > atrMax:
            continue
        rng = h[i] - l[i]
        if rng > giant * A:
            continue
        if sS != sE:
            hh = hr[i]
            if sS < sE:
                if hh < sS or hh >= sE:
                    continue
            else:
                if hh < sS and hh >= sE:
                    continue
        top = max(ef[i], es[i]); bot = min(ef[i], es[i])
        top1 = max(ef[i-1], es[i-1]); bot1 = min(ef[i-1], es[i-1])
        bull = ef[i] > es[i]
        body = abs(c[i] - o[i])
        lw = min(o[i], c[i]) - l[i]; uw = h[i] - max(o[i], c[i])
        bE = c[i] > o[i] and c[i-1] < o[i-1] and c[i] >= o[i-1] and o[i] <= c[i-1] and body >= engBody * A
        sE_ = c[i] < o[i] and c[i-1] > o[i-1] and c[i] <= o[i-1] and o[i] >= c[i-1] and body >= engBody * A
        bP = rng > 0 and lw >= pinWick * rng and uw <= pinOpp * rng
        sP = rng > 0 and uw >= pinWick * rng and lw <= pinOpp * rng
        weekend = dow[i] >= 5
        useTrend = mode == 0 or (mode == 2 and not weekend)
        if useTrend:
            pl = bE if trendPat == 0 else (bE or bP)
            ps = sE_ if trendPat == 0 else (sE_ or sP)
            L = bull and c[i] > top and (l[i-1] <= top1 or o[i] <= top) and es[i] > es[i-slope] and c[i] - top <= maxChase * A and pl
            S = (not bull) and c[i] < bot and (h[i-1] >= bot1 or o[i] >= bot) and es[i] < es[i-slope] and bot - c[i] <= maxChase * A and ps
        else:
            pl = (bE or bP) if revPat == 0 else (bE if revPat == 1 else bP)
            ps = (sE_ or sP) if revPat == 0 else (sE_ if revPat == 1 else sP)
            L = l[i] <= bot - stretch * A and pl
            S = h[i] >= top + stretch * A and ps
        if htfMode == 1:
            L = L and hb[i] == 1; S = S and hb[i] == -1
        elif htfMode == 2:
            L = L and hb[i] == -1; S = S and hb[i] == 1
        if dirMode == 1:
            S = False
        elif dirMode == 2:
            L = False
        if L == S:
            continue
        dd = 1 if L else -1
        e = c[i]
        slr = l[i] - slBuf * A if dd == 1 else h[i] + slBuf * A
        dist = max(abs(e - slr), minSl * A)
        if dist > maxSl * A:
            continue
        sl = e - dd * dist
        if (e * fi + sl * fo) / dist > maxFeeR:
            continue
        inT = True; d = dd; E = e; SL = sl; TP = e + dd * dist * rr; D = dist; eI = i; last = i
    return ent_t[:nt], rs[:nt], dirs[:nt], ext_t[:nt]

def stats(ent_t, rs, t0, t1):
    m = (ent_t >= t0) & (ent_t < t1)
    r = rs[m]; days = (t1 - t0) / 86400
    if len(r) == 0:
        return dict(n=0, perday=0, sumR=0, avgR=0, wr=0, pf=0, dd=0)
    eq = np.cumsum(r); dd = np.max(np.maximum.accumulate(np.r_[0, eq])[1:] - eq)
    gw = r[r > 0].sum(); gl = -r[r < 0].sum()
    return dict(n=len(r), perday=len(r) / days, sumR=r.sum(), avgR=r.mean(), wr=(r > 0).mean(),
                pf=gw / gl if gl > 0 else 99, dd=dd)
