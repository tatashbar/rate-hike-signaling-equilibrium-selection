import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))  # sibling modules
"""Full pools (rp, mp) on [lo,hi] at the project's parameter points, uniform prior (mp = midpoint) and others."""
import numpy as np, bandlib as bl, gen, json
from verify import dense
pts = [(1.6, .1, 1.), (2.5, .3, 3.), (1.15, .05, 1.), (1.6, .1, 10.), (1.3, .1, .3), (3.0, 0.0, 0.5), (3.0, 0.3, 0.5), (1.6, 0.0, 1.0), (2.5, 0.0, 3.0)]
for (B, C, a) in pts:
    g = bl.G(B, C, a)
    for lo in (-1.0, -0.5):
        mid = (lo + 1)/2
        for rp in (g.cFI*mid, 0.0, g.B*mid):
            P = bl.Profile(g, lo, 1.0, [('pool', lo, 1.0, float(rp), float(mid))], name='full pool')
            res = dense(P, n=2001, kg=0, kout=80, crits=('D1',))
            print(json.dumps(dict(B=B, C=C, a=a, D=g.D, regime=('real' if g.real else ('cpool' if a > g.D*(g.D-2) else 'fullpool')), lo=lo, rp=round(float(rp), 4), mp=mid, **res)), flush=True)
