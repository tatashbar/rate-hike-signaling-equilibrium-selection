"""Corrected grid scan (replaces the D1 counts of scan_low.py, whose 'gaps' included the spacing between grid types on
separating stretches).  Off-path rates are sampled only in the true gaps: the complement of the union of the on-path
rate intervals of the pieces, plus rates beyond the range.  Shapes: V1 (pool, Low stretch, separated jump, branch) and
V2 (pool, Low stretch, second pool, branch from the lower root above the pool rate) and V2u (the same with the
branch above the second pool from the upper root, i.e. in Up) and V2h (second pool at the higher of its two
rates, branch above from the lowest root above it), uniform prior at the paper's point."""
import sys, os, json, numpy as np
sys.dont_write_bytecode = True
import sys as _s, os as _o; _s.path[:0] = [_o.path.dirname(_o.path.abspath(__file__)), _o.path.join(_o.path.dirname(_o.path.abspath(__file__)), '..')]  # own folder and code/selC/finitepool
from fp_build import Builder, Density
from d1lib import check_profile
from noselC_scan import paper_params
_, a, D, C = [p for p in paper_params() if p[0] == 0.5 and p[1] == 4.0 and abs(p[2] - 17/24) < 1e-9][0]
B = D + C; bd = Builder(B, C, a, Density('uniform', -1.0, 1.0)); u = bd.up
def build(z1, z2, z3, z4=None, n=2001, top=0, p2=0):
    st = [('pool', z2, 0), ('ode', z3, 0)] + ([('pool', z4, p2)] if z4 is not None else []) + [('ode', None, top)]
    return bd.build((('ray', u, -1.0, z1), st, []), n=n)
def gaps(pcs):
    iv = []
    for x, y, kind, data in pcs:
        if kind == 'pool': iv.append((data[0], data[0]))
        else:
            w0, w1 = float(np.asarray(data(np.array([x])))[0]), float(np.asarray(data(np.array([y])))[0])
            iv.append((w0 + C * x, w1 + C * y))
    iv.sort(); out = []
    for (a0, b0), (a1, b1) in zip(iv[:-1], iv[1:]):
        if a1 > b0 + 1e-9: out.append((b0, a1))
    return out, iv[0][0], iv[-1][1]
def low_ok(z, r, m, z2, z3):
    sel = (z > z2 + 1e-9) & (z < z3 - 1e-9)
    return sel.any() and bool(np.all(r[sel] - C * z[sel] <= D * z[sel] + 1e-12))
def test(o, ng=80):
    z, r, m, pcs = o
    gs, rlo, rhi = gaps(pcs); rates = []
    for g0, g1 in gs: rates += list(np.linspace(g0, g1, ng + 2)[1:-1])
    span = rhi - rlo
    rates += list(np.linspace(rlo - 3 * span, rlo, 30, endpoint=False)) + list(np.linspace(rhi, rhi + 3 * span, 31)[1:])
    res = check_profile(B, C, a, z, r, m, -1.0, 1.0, np.array(rates))
    f = np.array(res['d1_fail']); where = []
    for k, (g0, g1) in enumerate(gs):
        n_ = int(np.sum((f > g0) & (f < g1)))
        if n_: where.append((k, n_))
    return res, gs, where
if __name__ == '__main__':
    rng = np.random.default_rng(int(sys.argv[1])); N = int(sys.argv[2]); shape = sys.argv[3]
    st = dict(tried=0, built=0, low=0, ic=0, d1=0, fail_gap_counts={}, examples=[])
    for _ in range(N):
        z1 = rng.uniform(-0.5, 0.9); z2 = rng.uniform(max(z1, 0) + 1e-3, 0.98); z3 = rng.uniform(z2 + 1e-3, 0.99)
        z4 = rng.uniform(z3 + 1e-3, 0.995) if shape in ('V2', 'V2u', 'V2h') else None
        st['tried'] += 1; o = build(z1, z2, z3, z4, top=1 if shape == 'V2u' else 0, p2=1 if shape == 'V2h' else 0)
        if o is None: continue
        st['built'] += 1
        if not low_ok(o[0], o[1], o[2], z2, z3): continue
        st['low'] += 1
        res, gs, where = test(o)
        if res['ic'] > 1e-7 or res['pbe_fail']: continue
        st['ic'] += 1
        if not res['d1_fail']: st['d1'] += 1
        for k, n_ in where: st['fail_gap_counts'][str(k)] = st['fail_gap_counts'].get(str(k), 0) + 1
        if len(st['examples']) < 8: st['examples'].append(dict(z=[z1, z2, z3, z4], ngaps=len(gs), fails_by_gap=where))
    print(json.dumps(st, indent=1)); json.dump(st, open(f'scan2_{shape}_{sys.argv[1]}.json', 'w'), indent=1)
