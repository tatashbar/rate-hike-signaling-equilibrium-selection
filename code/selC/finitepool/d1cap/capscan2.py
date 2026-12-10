import sys as _s, os as _o; _s.path[:0] = [_o.path.dirname(_o.path.abspath(__file__)), _o.path.join(_o.path.dirname(_o.path.abspath(__file__)), '..')]  # own folder and code/selC/finitepool
import mpmath as mp, sys
from necD1 import setup
from topgap import fam
from capscan import parts, delta
mp.mp.dps = 30
p = setup(mp.mpf(17) / 24, mp.mpf(55) / 432, 4)
def ok(x1, x2):
    f = fam(p, x1, x2)
    if f is None or f['z1'] <= 0: return None
    return f if f['rb'] <= max(parts(p, f)) else None
# for each x1, largest x2 passing (delta increases in x2 at fixed x1 near the edge); report delta there
rows = []
for e in ['0.2', '0.1', '0.05', '0.02', '0.01', '0.005', '0.001', '0.0001', '0.00001', '0']:
    x1 = 1 - mp.mpf(e)
    xs = [1 + mp.mpf(k) / 2000 for k in range(1, 2001)]
    passing = [x for x in xs if ok(x1, x) is not None]
    if not passing: rows.append((e, None)); print(e, 'none'); continue
    x2 = max(passing); f = ok(x1, x2)
    print('1-x1 =', e, ' largest passing x2 =', mp.nstr(x2, 6), ' delta_b =', mp.nstr(delta(p, f), 6), ' v_b-1 =', mp.nstr(f['vb'] - 1, 6),
          ' passing x2 range', mp.nstr(min(passing), 5), '-', mp.nstr(max(passing), 5), ' count', len(passing), flush=True)
