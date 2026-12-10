import sys as _s, os as _o; _s.path[:0] = [_o.path.dirname(_o.path.abspath(__file__)), _o.path.join(_o.path.dirname(_o.path.abspath(__file__)), '..')]  # own folder and code/selC/finitepool
import sys; sys.dont_write_bytecode = True
import numpy as np
from scan_low2 import build, gaps, test, B, C, a, D
from d1lib import d1_survivors, deterring_beliefs, Lfun
z0 = [0.19697649404743933, 0.4214961320213935, 0.7662802735110568, 0.9044822579351883]
for n in (2001, 6001):
    o = build(*z0, n=n); zz, r, m, pcs = o
    U = Lfun(B, C, a, r, m, zz)
    _, rlo, rhi = gaps(pcs)
    print('n', n, 'r(hi)', r[-1], 'w(hi)/hi', r[-1] - C, 'u0', (D + a) / (1 + a), 'm(hi)', m[-1])
    for rr in [0.41, 0.45, 0.5, 0.5537, 0.6, 0.8, 1.2, 1.6]:
        surv, ne = d1_survivors(B, C, a, rr, zz, U, -1.0, 1.0)
        if len(surv) == 0: print('  r', rr, 'no survivors'); continue
        fr = deterring_beliefs(B, C, a, rr, zz, U, zz[surv].min(), zz[surv].max(), -1.0, 1.0)
        print('  r', rr, 'surv', len(surv), 'hull', zz[surv].min(), zz[surv].max(), 'deter', fr[:2] if fr else fr)
