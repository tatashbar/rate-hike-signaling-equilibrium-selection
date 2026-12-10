import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))  # sibling modules
"""Uniform prior: end pools [za,hi] with gamma_lo below (and mirror [lo,zb] with gamma_hi above), mp = midpoint,
and full pools with mp = (lo+hi)/2. One-parameter families in rp. Dense D1 test of each built profile."""
import sys, json, numpy as np, bandlib as bl
from scipy.optimize import brentq
from multiprocessing import Pool
from verify import dense
def endpool_top(g, lo, hi, rp, GL):
    """za with gamma_lo(za) < rp and type za indifferent, mp=(za+hi)/2."""
    r, m = GL; zz = np.linspace(max(lo, m.min()) + 1e-9, min(hi, m.max()) - 1e-9, 2000)
    f = lambda z: g.L(np.interp(z, m, r), z, z) - g.L(rp, (z + hi)/2, z)
    v = f(zz); out = []
    for i in range(len(zz) - 1):
        if v[i]*v[i + 1] < 0:
            z = brentq(f, zz[i], zz[i + 1], xtol=1e-14)
            if np.interp(z, m, r) < rp: out.append(z)
    return out
def job(args):
    seed, region = args; rng = np.random.default_rng(seed)
    from search import draw
    B, C, a, lo, hi = draw(rng, region); g = bl.G(B, C, a); GL = bl.gamma(g, lo); recs = []
    for rp in np.linspace(g.cFI*lo, g.cFI*hi, 9)[1:-1]:
        for za in endpool_top(g, lo, hi, float(rp), GL):
            P = bl.Profile(g, lo, hi, [('sep', lo, za, GL), ('pool', za, hi, float(rp), (za + hi)/2)], name='endpool-top-uniform')
            res = dense(P, n=1501, kg=30, kout=40, crits=('D1',))
            recs.append(dict(seed=seed, region=region, B=B, C=C, a=a, lo=lo, kappa=g.kappa, name=P.name, za=za, rp=float(rp), jumps=bl.jump_P(P), band=bl.band_check(P), **res))
        if rng.random() < 0.3:
            P = bl.Profile(g, lo, hi, [('pool', lo, hi, float(rp), (lo + hi)/2)], name='fullpool-uniform')
            res = dense(P, n=1001, kg=0, kout=50, crits=('D1',))
            recs.append(dict(seed=seed, region=region, B=B, C=C, a=a, lo=lo, kappa=g.kappa, name=P.name, rp=float(rp), jumps=[], band=bl.band_check(P), **res))
    return recs
if __name__ == '__main__':
    region, n = sys.argv[1], int(sys.argv[2]); out = []
    with Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 2) as p:
        for rs in p.imap_unordered(job, [(5000 + i, region) for i in range(n)]): out += rs
    json.dump(out, open(f'uniform_{region}.json', 'w'), default=float)
    from collections import Counter
    print(region, 'built', len(out), Counter((o['name'], o['ic'] < 1e-7 and o['D1']['iter_fail'] == 0) for o in out))
    for o in out:
        if o['ic'] < 1e-7 and o['D1']['iter_fail'] == 0 and o['name'] != 'fullpool-uniform' or (o['name'] == 'fullpool-uniform' and o['D1']['iter_fail'] == 0 and o['region'] != 'fullpool'):
            print(json.dumps({k: o[k] for k in ('seed', 'name', 'B', 'C', 'a', 'lo', 'kappa', 'rp', 'jumps')} | {'za': o.get('za')}, default=float)[:500])
