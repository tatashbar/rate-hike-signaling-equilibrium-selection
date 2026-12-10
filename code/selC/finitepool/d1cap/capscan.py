import sys as _s, os as _o; _s.path[:0] = [_o.path.dirname(_o.path.abspath(__file__)), _o.path.join(_o.path.dirname(_o.path.abspath(__file__)), '..')]  # own folder and code/selC/finitepool
"""D1 cap on the jump above a pool, family A, any prior.  In units of the pool belief y (homogeneity), a pool is
(x1, x2) = (z1/y, z2/y) with x1 < 1 < x2.  Proposition (topgap): D1 at every rate of the gap above the pool needs
  r_b <= r_* = max(rbar, rhat, rtil),  rbar = w_p + C max(y, (2w_p - Dy)/D),  rhat = z1(2C(u_+-D) + Dc)/D,
  rtil = (kappa w_p - a C^2 z1)/(B D)   (beyond rtil, z1's best belief on Mx(z1) is m*).
We report the largest start deficit delta_b = B - r'(z2+) (and v_b) over the feasible (x1, x2) region."""
import mpmath as mp, numpy as np, sys, json
from necD1 import setup, L
from topgap import fam
mp.mp.dps = 30
def parts(p, f):
    D, C, a, B, up, c = [p[k] for k in ('D', 'C', 'a', 'B', 'up', 'c')]
    wp, y, z1 = f['wp'], f['y'], f['z1']
    kap = B * B + a * C * C
    rbar = wp + C * (y if D * y >= wp else (2 * wp - D * y) / D)
    rhat = z1 * (2 * C * (up - D) + D * c) / D
    rtil = (kap * wp - a * C * C * z1) / (B * D)
    return rbar, rhat, rtil
def delta(p, f):
    D, C, a, B = p['D'], p['C'], p['a'], p['B']
    P, Q = D * f['z2'] - f['wb'], f['z2'] - f['wb']
    return B - (D * P / (P + a * Q) + C)
def scan(p, n=200, x1lo=0.5, x2hi=1.5):
    best = None; cnt = dict(feas=0, d1=0)
    for i in range(1, n):
        x1 = x1lo + (1 - x1lo) * mp.mpf(i) / n
        for j in range(1, n):
            x2 = 1 + (x2hi - 1) * mp.mpf(j) / n
            f = fam(p, x1, x2)
            if f is None or f['z1'] <= 0: continue
            cnt['feas'] += 1
            if f['rb'] > max(parts(p, f)): continue
            cnt['d1'] += 1
            d = delta(p, f)
            if best is None or d > best[0]: best = (d, x1, x2, f['vb'])
    return best, cnt
if __name__ == '__main__':
    p = setup(mp.mpf(17) / 24, mp.mpf(55) / 432, 4)
    # uniform prior: x1 = 1-s, x2 = 1+s: bisection for the largest s passing the necessary condition
    lo, hi = mp.mpf('0.04'), mp.mpf('0.06')
    for _ in range(60):
        s = (lo + hi) / 2; f = fam(p, 1 - s, 1 + s)
        if f['rb'] <= max(parts(p, f)): lo = s
        else: hi = s
    f = fam(p, 1 - lo, 1 + lo)
    print('uniform: largest s =', mp.nstr(lo, 8), 'v_b-1 =', mp.nstr(f['vb'] - 1, 6), 'delta_b =', mp.nstr(delta(p, f), 6),
          'binding part:', [mp.nstr((x - f['rp']) / (f['rb'] - f['rp']), 6) for x in parts(p, f)])
    best, cnt = scan(p, n=int(sys.argv[1]) if len(sys.argv) > 1 else 120)
    print('any prior: feasible', cnt, 'max delta_b =', mp.nstr(best[0], 6), 'at x1, x2 =', mp.nstr(best[1], 5), mp.nstr(best[2], 5), 'v_b-1 =', mp.nstr(best[3] - 1, 6))
