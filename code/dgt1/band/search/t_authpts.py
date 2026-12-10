import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))  # sibling modules
"""At the project's own complex-case points, uniform prior on [lo,1]: end pools [za,1] with gamma_lo below (mp=(za+1)/2),
and their mirrors [lo,zb] with gamma_hi above (mp=(lo+zb)/2). Dense D1, then D2/NWBR for survivors."""
import json, numpy as np, bandlib as bl
from scipy.optimize import brentq
from verify import dense
from t_uniform import endpool_top
def endpool_bot(g, lo, hi, rp, GH):
    r, m = GH; zz = np.linspace(max(lo, m.min()) + 1e-9, min(hi, m.max()) - 1e-9, 2000)
    f = lambda z: g.L(np.interp(z, m, r), z, z) - g.L(rp, (z + lo)/2, z)
    v = f(zz); out = []
    for i in range(len(zz) - 1):
        if v[i]*v[i + 1] < 0:
            z = brentq(f, zz[i], zz[i + 1], xtol=1e-14)
            if np.interp(z, m, r) > rp: out.append(z)
    return out
if __name__ == '__main__':
    pts = [(1.6, .1, 1.), (2.5, .3, 3.), (1.3, .1, .3), (1.97, .55, .06), (2.3231, 0.3699, 0.1657), (1.6, .1, .3), (2.5, .3, 1.)]
    for (B, C, a) in pts:
        g = bl.G(B, C, a)
        for lo in (-1.0, -0.5):
            hi = 1.0; GL = bl.gamma(g, lo); GH = bl.gamma(g, hi); nb = ns = 0; ex = None
            for rp in np.linspace(g.cFI*lo, g.cFI*hi, 41)[1:-1]:
                for side in ('top', 'bot'):
                    zs = endpool_top(g, lo, hi, float(rp), GL) if side == 'top' else endpool_bot(g, lo, hi, float(rp), GH)
                    for z in zs:
                        pcs = [('sep', lo, z, GL), ('pool', z, hi, float(rp), (z + hi)/2)] if side == 'top' else [('pool', lo, z, float(rp), (lo + z)/2), ('sep', z, hi, GH)]
                        P = bl.Profile(g, lo, hi, pcs, name='endpool-' + side); nb += 1
                        res = dense(P, n=1501, kg=30, kout=40, crits=('D1',))
                        if res['ic'] < 1e-7 and res['D1']['iter_fail'] == 0:
                            ns += 1; res2 = dense(P, n=3001, kg=40, kout=60, crits=('D1', 'D2', 'NWBR'))
                            rec = dict(B=B, C=C, a=a, lo=lo, side=side, rp=float(rp), edge=z, kappa=g.kappa, jumps=bl.jump_P(P), band=bl.band_check(P), **res2)
                            print(json.dumps(rec, default=float), flush=True)
            print('point', (B, C, a), 'lo', lo, 'built', nb, 'D1-iter survivors (coarse)', ns, flush=True)
