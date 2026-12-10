"""Dense D1 scan (300 rates per gap, 60 outside, n=4001) of the R3 survivors rechecked in r3_fine.json, and of the
outside-band counterexample pool in proof/counter_check.py. A narrow failing window was missed by the coarse scan for two-pool profiles."""
import sys, json, numpy as np
import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); sys.path[:0] = [_HERE, _os.path.join(_HERE, '..', '..', 'selC', 'iterselect')]
from multiprocessing import Pool
from dlib import *; from dgt1 import riley_half, sample; from r3 import R3
def scan(P, n=4001):
    g = P.g; zs, r, m = P.grid(n); v, U = onpath_ic(g, zs, r, m)
    u = np.r_[np.geomspace(1e-8, .5, 100), 1 - np.geomspace(1e-8, .5, 100), np.linspace(.005, .995, 100)]
    xs = np.concatenate([a_ + (b_ - a_)*u for a_, b_ in P.gaps()] + [r.max() + np.geomspace(1e-8, 5, 30), r.min() - np.geomspace(1e-8, 5, 30)])
    fail = [float(t) for t in xs if not d1_test(g, zs, U, t, P.lo, P.hi)['deterred']]
    return dict(ic=float(v), d1_fail=len(fail), rates=len(xs), first=fail[:3])
def job(x):
    if x.get('kind') == 'counter':
        from t1 import build; from kappa import kappa
        B, C, a = 2.3231, 0.3699, 0.1657
        d = json.load(open(_os.path.join(_HERE, 'outside_band.json')))
        y = [y for y in d if y['status'] == 'D1' and abs(y['B'] - B) < 1e-3 and abs(y['rp'] + 0.5) < 1e-9][0]
        P = [P for P in build(y['B'], y['C'], y['a'], y['lo'], 1.0, y['rp'], y['mp'], tuple(y['roots'])) if abs(P.zb - y['zb']) < 1e-9][0]
        return dict(kind='counterexample', **scan(P))
    B, C, a = x['B'], x['C'], x['a']; g = Game(B, C, a); lo = -1.0
    sb = riley_half(g, lo, zstop=x['za']*1.0000001); r, m = sample(sb, 40000); o = np.argsort(m); r, m = r[o], m[o]; k = np.r_[True, np.diff(m) > 1e-14]
    P = R3(g, lo, 1.0, x['za'], x['mp'], x['root'], (r[k], m[k]))
    return dict(kind='R3', B=B, C=C, a=a, za=x['za'], root=x['root'], **scan(P))
if __name__ == '__main__':
    sel = json.load(open('r3_fine.json')) + [dict(kind='counter')]
    out = []
    with Pool(4) as pool:
        for o in pool.imap_unordered(job, sel): out.append(o); print(o, flush=True)
    json.dump(out, open('r3_dense.json', 'w'), default=float)
