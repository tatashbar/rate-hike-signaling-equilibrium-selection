import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))  # sibling modules
import json, bandlib as bl, gen
from verify import dense
g = bl.G(2.3231, 0.3699, 0.1657)
for P in gen.single_pool(g, -1., 1., -0.5, -1/3, 'riley', 'riley'):
    res = dense(P, n=4001, kg=60, kout=80, crits=('D1', 'D2', 'NWBR'))
    print(json.dumps(dict(pieces=[(p[0], p[1], p[2]) for p in P.pieces], jumps=bl.jump_P(P), kappa=g.kappa, **res), default=float))
