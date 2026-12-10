"""Interval certificate (mpmath.iv, 40 digits): with a uniform prior at the paper point, the one-pool family-A
profile with relative pool width s fails D1 at the top of the gap above the pool for every s in [S0, S1]:
r_b > max(rbar, rhat, rtil) (Proposition topgap), with on-path IC (w_p > u_+ z1, w_b > w_p) and w_p > D y certified
on each s-interval.  Units of the pool belief (y = 1; everything is homogeneous)."""
import mpmath as mp, sys, json
iv = mp.iv; iv.dps = 40
D = iv.mpf(17) / 24; C = iv.mpf(55) / 432; a = iv.mpf(4); B = D + C
S = iv.sqrt(a * (a + 4 * D * (1 - D))); up = ((2 * D + a) + S) / (2 * (1 + a)); u0 = (D + a) / (1 + a)
c = up + C; K = a * (1 - up); kap = B * B + a * C * C
def L(r, m, z): return (B * m - r)**2 + a * (z + C * m - r)**2
def margins(s):
    y = iv.mpf(1); z1, z2 = 1 - s, 1 + s
    A1 = -2 * (B * y + a * (z1 + C * y)); A0 = (B * y)**2 + a * (z1 + C * y)**2 - K * z1**2
    rp = (-A1 + iv.sqrt(A1 * A1 - 4 * (1 + a) * A0)) / (2 * (1 + a)); wp = rp - C * y
    g = L(rp, y, z2) - ((D - u0) * z2)**2 - a * ((1 - u0) * z2)**2
    wb = u0 * z2 + iv.sqrt(g / (1 + a)); rb = wb + C * z2
    rbar = wp + C * (2 * wp - D * y) / D
    rhat = z1 * (2 * C * (up - D) + D * c) / D
    rtil = (kap * wp - a * C * C * z1) / (B * D)
    return dict(ic1=wp - up * z1, ic2=wb - wp, wpDy=wp - D * y, top_bar=rb - rbar, top_hat=rb - rhat, top_til=rb - rtil, vb1=wb / z2 - 1)
def lo(x): return mp.mpf(x.a)
if __name__ == '__main__':
    S0, S1, n = mp.mpf(sys.argv[1]), mp.mpf(sys.argv[2]), int(sys.argv[3])
    mins = None; ok = True
    for k in range(n):
        s = iv.mpf([S0 + (S1 - S0) * k / n, S0 + (S1 - S0) * (k + 1) / n])
        mg = margins(s)
        lows = {k_: lo(v) for k_, v in mg.items() if k_ != 'vb1'}
        if min(lows.values()) <= 0: ok = False; print('FAIL on', s, lows); break
        mins = lows if mins is None else {k_: min(mins[k_], lows[k_]) for k_ in lows}
    out = dict(S0=str(S0), S1=str(S1), n=n, ok=ok, min_lower_bounds={k_: float(v) for k_, v in (mins or {}).items()})
    print(json.dumps(out, indent=1))
    json.dump(out, open(f'cert_cap_uniform_{sys.argv[1]}_{sys.argv[2]}.json', 'w'), indent=1)
