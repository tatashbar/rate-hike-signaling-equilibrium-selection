"""Triage of gsolve.py apparent survivors (passed coarse D1 and coarse iterated D1):
  1. Proposition PP certificate (pp_prop.cert) -> fails D1 (proved).
  2. Medium scan: 150 uniform + 60 end-geometric rates per gap, 40 outside, n=1501 -> fails if any rate is not deterred.
  3. The rest: dense scan (r3_dense.scan, n=4001) and fine iterated D1 (n=4001, 12 rates per gap).
Writes per-profile outcome and the in-band jump signs. Run: python3 gtriage.py IN.json OUT.json"""
import sys, json, numpy as np
import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); sys.path[:0] = [_HERE, _os.path.join(_HERE, '..', '..', 'selC', 'iterselect')]
from multiprocessing import Pool
import gsolve
from gsolve import GP, Game, evaluate
from dlib import onpath_ic, d1_test
from pp_prop import cert
from r3_dense import scan
def rebuild(x):
    g = Game(x['B'], x['C'], x['a']); pieces = []
    for p in x['full']:
        q = dict(p)
        if 'zz' in q: q['zz'] = np.array(q['zz']); q['rr'] = np.array(q['rr'])
        pieces.append(q)
    return GP(g, x['lo'], x['hi'], pieces)
def medium(P, n=1501):
    g = P.g; zs, r, m = P.grid(n); v, U = onpath_ic(g, zs, r, m)
    u = np.r_[np.linspace(.003, .997, 150), np.geomspace(1e-8, .2, 30), 1 - np.geomspace(1e-8, .2, 30)]
    xs = np.concatenate([a_ + (b_ - a_)*u for a_, b_ in P.gaps()] + [r.max() + np.geomspace(1e-8, 5, 20), r.min() - np.geomspace(1e-8, 5, 20)])
    for t in xs:
        if not d1_test(g, zs, U, t, P.lo, P.hi)['deterred']: return float(t)
    return None
def job(x):
    out = dict(group=x.get('group'), seed=x['seed'], sig=x['sig'], B=x['B'], C=x['C'], a=x['a'], lo=x['lo'], hi=x['hi'], real=x['real'], kappa=x['kappa'],
               jumps=x['jumps'], pieces=x['pieces'])
    if cert(x): out['outcome'] = 'fails D1 (Prop PP)'; return out
    P = rebuild(x); t = medium(P)
    if t is not None: out['outcome'] = 'fails D1 (medium scan)'; out['rate'] = t; return out
    s = scan(P); out['dense'] = s
    if s['d1_fail']: out['outcome'] = 'fails D1 (dense scan)'; return out
    ev = evaluate(P, n=4001, k=20, nout=30, iter_k=12); out['fine'] = {k: (v if isinstance(v, str) else bool(v) if isinstance(v, (bool, np.bool_)) else v) for k, v in ev.items()}
    out['outcome'] = 'survives' if ev['status'] == 'D1' and ev['iter_survives'] else 'fails (fine %s)' % ev['status'] if ev['status'] != 'D1' else 'fails iterated D1 (fine)'
    return out
if __name__ == '__main__':
    d = [x for x in json.load(open(sys.argv[1])) if x.get('status') == 'D1' and x.get('iter_survives')]
    print('apparent survivors:', len(d), flush=True); res = []
    from collections import Counter
    with Pool(4) as pool:
        for i, o in enumerate(pool.imap_unordered(job, d)):
            res.append(o)
            if i % 20 == 0 or i == len(d) - 1:
                json.dump(res, open(sys.argv[2], 'w'), default=float); print(i + 1, dict(Counter(r['outcome'] for r in res)), flush=True)
    json.dump(res, open(sys.argv[2], 'w'), default=float)
