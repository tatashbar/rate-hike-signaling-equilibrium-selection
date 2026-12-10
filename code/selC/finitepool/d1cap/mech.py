import sys, os, numpy as np
sys.dont_write_bytecode = True
import sys as _s, os as _o; _s.path[:0] = [_o.path.dirname(_o.path.abspath(__file__)), _o.path.join(_o.path.dirname(_o.path.abspath(__file__)), '..')]  # own folder and code/selC/finitepool
from fp_build import Builder, Density
from d1lib import Lfun, d1_survivors, deterring_beliefs
from noselC_scan import paper_params
_, a, D, C = [p for p in paper_params() if p[0] == 0.5 and p[1] == 4.0 and abs(p[2] - 17/24) < 1e-9][0]
B = D + C; bd = Builder(B, C, a, Density('uniform', -1.0, 1.0)); u = bd.up; c = u + C
y, s = 0.2, float(sys.argv[1]); z1, z2 = y * (1 - s), y * (1 + s)
z, r, m, pcs = bd.build((('ray', u, -1.0, z1), [('pool', z2, 0), ('ode', None, 0)], []), n=16001)
rp = [p for p in pcs if p[2] == 'pool'][0][3][0]
ode = [p for p in pcs if p[2] == 'fun' and abs(p[0] - z2) < 1e-12][0][3]
rb = float(np.asarray(ode(np.array([z2])))[0]) + C * z2
U = Lfun(B, C, a, r, m, z)
for t in map(float, sys.argv[2:]):
    rr = rp + t * (rb - rp)
    sv, ne = d1_survivors(B, C, a, rr, z, U, -1.0, 1.0)
    det = deterring_beliefs(B, C, a, rr, z, U, -1.0, 1.0, -1.0, 1.0)
    zs = z[sv]
    print(f't={t}: survivors n={len(sv)} hull [{zs.min():.5f},{zs.max():.5f}]  sample {np.unique(np.round(zs,4))[:12]}  deterring {[(round(x,5),round(y_,5)) for x,y_ in det]}  z1={z1:.4f} z2={z2:.4f}')
