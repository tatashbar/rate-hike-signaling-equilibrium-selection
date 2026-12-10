import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))  # sibling modules
"""Dense re-test of selected survivors: fine grid, dense off-path rates, iterated D1, D2 and NWBR."""
import sys, json, numpy as np, bandlib as bl, gen, itlib
def rebuild(rec):
    g = bl.G(rec['B'], rec['C'], rec['a']); lo, hi = rec['lo'], 1.0
    pl = [p for p in rec['pieces'] if p[0] == 'pool']
    if rec['name'] == 'double-Riley': return gen.double_riley(g, lo, hi)
    if rec['name'].startswith('Riley-'): return gen.riley_one(g, lo, hi, rec['name'][6:])
    _, za, zb, rp, mp = pl[0]
    kdn, kup = rec['name'][5:-1].split(',')
    Ps = gen.single_pool(g, lo, hi, rp, mp, kup, kdn, zb=zb, za=za)
    return min(Ps, key=lambda P: abs(P.pieces[[p[0] for p in P.pieces].index('pool')][1] - za) + abs(P.pieces[[p[0] for p in P.pieces].index('pool')][2] - zb))
def dense(P, n=4001, kg=40, kout=60, crits=('D1', 'D2', 'NWBR'), tolg=1e-9):
    g = P.g; zs, r, m = P.grid(n, nb=80); viol, U = bl.onpath_ic(g, zs, r, m)
    f = np.r_[np.geomspace(1e-5, 0.5, kg//2), 1 - np.geomspace(1e-5, 0.5, kg//2)]
    rates = []
    for a_, b_ in P.gaps(): rates += list(a_ + (b_ - a_)*f)
    lr, hr = r.min(), r.max(); S = max(hr - lr, abs(g.cFI)*(P.hi - P.lo), g.B*(P.hi - P.lo))
    o = np.geomspace(1e-5, 4*S, kout); rates += list(hr + o) + list(lr - o)
    out = dict(ic=viol, n=len(zs), nrates=len(rates))
    for c in crits:
        one = it = 0; worst = -np.inf
        for x in rates:
            o1 = itlib.iterate(g.B, g.C, g.a, x, zs, U, P.lo, P.hi, crit=c, maxround=1); one += o1['minE'] > tolg
            oi = itlib.iterate(g.B, g.C, g.a, x, zs, U, P.lo, P.hi, crit=c); it += oi['minE'] > tolg; worst = max(worst, oi['minE'])
        out[c] = dict(one_round_fail=int(one), iter_fail=int(it), worst_minE=float(worst))
    return out
if __name__ == '__main__':
    picks = json.load(open(sys.argv[1]))
    for rec in picks:
        P = rebuild(rec); res = dense(P)
        print(json.dumps(dict(seed=rec['seed'], region=rec.get('region'), name=rec['name'], B=rec['B'], C=rec['C'], a=rec['a'], lo=rec['lo'],
                              pool=[p for p in rec['pieces'] if p[0] == 'pool'], jumps=bl.jump_P(P), band=bl.band_check(P), **res), default=float), flush=True)
