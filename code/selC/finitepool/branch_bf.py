"""For every uniform-prior D1 pass in uniform_scan.json: slope of the local-IC branch where it meets the pool,
from the ODE itself (w' = D P/(P + a Q), P = Dz - w, Q = z - w), and whether the branch backfires there (0 < r' < B).
Also the extent of the backfiring part of the branch on a fine grid."""
import json, numpy as np
from collections import Counter, defaultdict
from fp_build import Builder, Density
R = json.load(open('uniform_scan.json')); P = [r for r in R if r['d1_pass']]
out = []
for r in P:
    D, C, a, y, s, fam, k1, k2 = r['D'], r['C'], r['a'], r['y'], r['s'], r['fam'], r['k1'], r['k2']
    B = D + C; bd = Builder(B, C, a, Density('uniform', -1.0, 1.0)); up = bd.up
    eps = s * abs(y); z1, z2 = y - eps, y + eps
    spec = (('ray', up, -1.0, z1), [('pool', z2, k1), ('ode', None, k2)], []) if fam == 'A' else (('ray', up, z2, 1.0), [], [('pool', z1, k1), ('ode', None, k2)])
    o = bd.build(spec, n=801); z, rr, m, pcs = o
    zb = z2 if fam == 'A' else z1
    ode = [p for p in pcs if p[2] == 'fun' and ((fam == 'A' and abs(p[0] - z2) < 1e-12) or (fam == 'B' and abs(p[1] - z1) < 1e-12))][0]
    f = ode[3]; wb = float(np.asarray(f(np.array([zb])))[0])
    Pz, Qz = D * zb - wb, zb - wb
    wp = D * Pz / (Pz + a * Qz); rp_ = wp + C
    zz = np.linspace(ode[0], ode[1], 40001); w = np.asarray(f(zz)); rz = w + C * zz; Pz_ = B * zz - rz
    bfm = (np.diff(rz) > 0) & (np.diff(Pz_) > 0)
    out.append(dict(r, rprime_at_pool=rp_, B=B, branch_bf_at_pool=bool(0 < rp_ < B), branch_bf_share=float(bfm.mean()),
                    branch_bf_len=float(bfm.sum() * (zz[1] - zz[0]))))
json.dump(out, open('uniform_branch_bf.json', 'w'))
cnt = Counter((o['rho'], o['a'], round(o['D'], 3), o['branch_bf_at_pool']) for o in out)
g = defaultdict(lambda: [0, 0, 0.0])
for o in out:
    k = (o['rho'], o['a'], round(o['D'], 3)); g[k][0] += 1; g[k][1] += o['branch_bf_at_pool']; g[k][2] = max(g[k][2], o['branch_bf_len'])
print('D1 passes', len(out), 'with branch backfire at the pool', sum(o['branch_bf_at_pool'] for o in out))
for k in sorted(g): print(k, 'passes', g[k][0], 'branch backfire', g[k][1], 'max backfiring length %.4f' % g[k][2])
