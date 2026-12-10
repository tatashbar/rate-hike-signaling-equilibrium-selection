import sys as _s, os as _o; _s.path[:0] = [_o.path.dirname(_o.path.abspath(__file__)), _o.path.join(_o.path.dirname(_o.path.abspath(__file__)), '..')]  # own folder and code/selC/finitepool
import sys; sys.dont_write_bytecode = True
import numpy as np
from scan_low2 import build, gaps, B, C, a, D
from d1lib import d1_survivors, deterring_beliefs, Lfun
u0 = (D + a) / (1 + a)
for z0 in ([0.41125599870235763, 0.7485831306473405, 0.832942864959331, 0.8379321931401362],
           [0.31179024478937967, 0.6241526779097717, 0.6861986441253842, 0.8015062383961612]):
    o = build(*z0, p2=1); zz, r, m, pcs = o
    U = Lfun(B, C, a, r, m, zz); gs, rlo, rhi = gaps(pcs)
    p2 = [d for x, y, k, d in pcs if k == 'pool'][1]; rp, y2 = p2
    i_e = np.searchsorted(zz, z0[2]) - 1
    print('z', np.round(z0, 4), 'gap2', gs[2], 'r_p2', rp, 'w_p2', rp - C * y2, 'D y2', D * y2, 'y2', y2, 'w_e/z_e', (r[i_e] - C * zz[i_e]) / zz[i_e])
    for t in (0.02, 0.3, 0.6, 0.9, 0.98):
        rr = gs[2][0] + t * (gs[2][1] - gs[2][0])
        surv, ne = d1_survivors(B, C, a, rr, zz, U, -1.0, 1.0)
        print('   t', t, 'r', round(rr, 5), 'surv hull', (zz[surv].min(), zz[surv].max()) if len(surv) else None, 'n', len(surv))
