"""Do the backfiring-core and split-core profiles survive ITERATED D1 (responses restricted to
the hull of the previous round's survivors)?  Reports gap rates at which no belief on the
final survivor hull deters."""
import numpy as np
from backfire_core import build_core
from split_core import build_split
from d1lib import Lfun, iterated_d1, deterring_beliefs, offpath_rates
lo, hi = -1.0, 1.0
def run(name, B, C, a, z, r, m):
    U = Lfun(B, C, a, r, m, z)
    rates, gaps = offpath_rates(r, lo_pad=1, hi_pad=1, n_out=5, n_gap=40)
    fails = 0; tot = 0
    for (x, y) in gaps:
        for rr in np.linspace(x, y, 42)[1:-1]:
            tot += 1
            s, (ml, mh) = iterated_d1(B, C, a, rr, z, U, lo, hi)
            if len(s) == 0: continue
            if not deterring_beliefs(B, C, a, rr, z, U, ml, mh, lo, hi): fails += 1
    print(f"{name}: iterated-D1 failures at {fails}/{tot} gap rates")
for (B, C, a, zz) in ((0.8, 0.76, 0.25, 0.4), (0.9, 0.81, 0.5, 0.4)):
    z, w, info = build_core(B, C, a, lo, hi, -zz, zz, 801)
    run(f"core B={B} C={C} a={a} zh={zz}", B, C, a, z, w + C * z, z.copy())
    z, r, m, info = build_split(B, C, a, zz, n=801)
    run(f"split B={B} C={C} a={a} zh={zz}", B, C, a, z, r, m)
