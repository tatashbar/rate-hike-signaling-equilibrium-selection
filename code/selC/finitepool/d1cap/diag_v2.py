import sys as _s, os as _o; _s.path[:0] = [_o.path.dirname(_o.path.abspath(__file__)), _o.path.join(_o.path.dirname(_o.path.abspath(__file__)), '..')]  # own folder and code/selC/finitepool
import sys; sys.dont_write_bytecode = True
import numpy as np, json
from scan_low2 import build, gaps, test, B, C, a, D
for z in [[0.19697649404743933, 0.4214961320213935, 0.7662802735110568, 0.9044822579351883],
          [0.3056141172975446, 0.6316892913234551, 0.8860117775063845, 0.9880988123237753],
          [0.36401814711655467, 0.7519275705677939, 0.7888535800758583, 0.960857883001887]]:
    o = build(*z); res, gs, where = test(o)
    zz, r, m, pcs = o
    gsr, rlo, rhi = gaps(pcs)
    f = np.array(res['d1_fail'])
    print('z', np.round(z, 4), 'range', round(rlo, 5), round(rhi, 5), 'gaps', [(round(x, 5), round(y, 5)) for x, y in gs])
    print('  pieces', [(round(x, 4), None if y is None else round(y, 4), k) for x, y, k, d in pcs])
    print('  n fail', len(f), 'below', int(np.sum(f < rlo)), 'above', int(np.sum(f > rhi)), 'min/max fail', f.min(), f.max())
    print('  keys', list(res.keys()))
