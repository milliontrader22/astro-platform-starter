from prep import *
raw = load1m("BTCUSDT")
for tf in [1, 3, 5, 15, 30, 60]:
    d = TF("BTCUSDT", tf, raw)
    et, rs, dr = d.run(default_p(), 9, 21, 0)
    s = stats(et, rs, T0, TE)
    print(f"tf={tf:>3} n={s['n']:6d} /dia={s['perday']:.2f} sumR={s['sumR']:8.1f} avgR={s['avgR']:+.3f} wr={s['wr']:.2f} pf={s['pf']:.2f}")
