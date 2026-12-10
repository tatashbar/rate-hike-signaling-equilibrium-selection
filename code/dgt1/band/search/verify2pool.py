import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))  # sibling modules
"""Dense re-test of the two-pool profiles that passed one-round D1 (coarse) but failed iterated D1, and whose band test fails."""
import json, numpy as np, bandlib as bl, gen2
from verify import dense
recs = []
for R in ['cpool', 'fullpool', 'any']:
    recs += [r for r in json.load(open(f'search2_{R}.json')) if r['status'] == 'iter-fail']
for r in recs:
    g = bl.G(r['B'], r['C'], r['a']); lo, hi = r['lo'], 1.0
    pools = [p for p in r['pieces'] if p[0] == 'pool']; (_, za, zb, rA, mA), (_, zc, zd, rB, mB) = pools
    low, root, up = r['name'][6:-1].split(',')
    Ps = gen2.two_pool(g, lo, hi, rA, mA, rB, mB, zc, root, low, up, bl.gamma(g, hi), bl.gamma(g, lo))
    P = min(Ps, key=lambda P: sum(abs(a - b) for a, b in zip([p[1] for p in P.pieces], [p[1] for p in r['pieces']])))
    res = dense(P, n=3001, kg=40, kout=60, crits=('D1',))
    print(json.dumps(dict(region=r['region'], seed=r['seed'], name=r['name'], B=r['B'], C=r['C'], a=r['a'], lo=lo, kappa=g.kappa,
                          pools=pools, jumps=bl.jump_P(P), band=bl.band_check(P), **res), default=float), flush=True)
