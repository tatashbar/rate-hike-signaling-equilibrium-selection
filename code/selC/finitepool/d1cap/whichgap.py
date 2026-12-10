import sys, os, numpy as np
sys.dont_write_bytecode = True
import sys as _s, os as _o; _s.path[:0] = [_o.path.dirname(_o.path.abspath(__file__)), _o.path.join(_o.path.dirname(_o.path.abspath(__file__)), '..')]  # own folder and code/selC/finitepool
from fp_build import Builder, Density
from d1lib import check_profile
from noselC_scan import paper_params
_, a, D, C = [p for p in paper_params() if p[0] == 0.5 and p[1] == 4.0 and abs(p[2] - 17/24) < 1e-9][0]
B = D + C; bd = Builder(B, C, a, Density('uniform', -1.0, 1.0)); u = bd.up; c = u + C
for s in map(float, sys.argv[2:]):
    y = float(sys.argv[1]); z1, z2 = y * (1 - s), y * (1 + s)
    z, r, m, pcs = bd.build((('ray', u, -1.0, z1), [('pool', z2, 0), ('ode', None, 0)], []), n=8001)
    rp = [p for p in pcs if p[2] == 'pool'][0][3][0]
    ode = [p for p in pcs if p[2] == 'fun' and abs(p[0] - z2) < 1e-12][0][3]
    rb = float(np.asarray(ode(np.array([z2])))[0]) + C * z2
    g1 = np.linspace(c * z1, rp, 302)[1:-1]; g2 = np.linspace(rp, rb, 302)[1:-1]
    res = check_profile(B, C, a, z, r, m, -1.0, 1.0, np.r_[g1, g2])
    f = np.array(res['d1_fail'])
    n1 = int(np.sum((f > c * z1) & (f < rp))); n2 = int(np.sum((f > rp) & (f < rb)))
    print(f's={s}: gap1 fails {n1}/300, gap2 fails {n2}/300', (f.min() - rp) / (rb - rp) if n2 else '', flush=True)
