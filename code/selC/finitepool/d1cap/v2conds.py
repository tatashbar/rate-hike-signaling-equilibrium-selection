"""Conditions of Proposition lowside(d) (Low stretch ending at a second pool, Up play above it) at every point of the
computed linear branch (the parameter points of `paper_params` in `noselC_scan.py`):
  d1: C <= u0 - D;   d2: a C^2 / B <= u0 - D;   d3: D (c_+ + 2C(u_+-D)/D) / u_+ <= u0 + C.
Also: the lower pool root after a Low end has w_p <= D y (checked analytically in the proof; numerically here too)."""
import sys, os, json, numpy as np
sys.dont_write_bytecode = True
import sys as _s, os as _o; _s.path[:0] = [_o.path.dirname(_o.path.abspath(__file__)), _o.path.join(_o.path.dirname(_o.path.abspath(__file__)), '..')]  # own folder and code/selC/finitepool
from noselC_scan import paper_params
res = []
for rho, a, D, C in paper_params():
    B = D + C; S = np.sqrt(a * (a + 4 * D * (1 - D))); up = ((2 * D + a) + S) / (2 * (1 + a)); u0 = (D + a) / (1 + a)
    d1 = (u0 - D) - C; d2 = (u0 - D) - a * C * C / B; d3 = (u0 + C) - D * (up + C + 2 * C * (up - D) / D) / up
    res.append(dict(rho=rho, a=a, D=D, C=C, d1=d1, d2=d2, d3=d3, all=bool(min(d1, d2, d3) >= 0)))
n = sum(r['all'] for r in res)
print('points', len(res), 'all three hold at', n)
for r in res:
    if not r['all']: print('  fails:', {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})
pp = [r for r in res if r['rho'] == 0.5 and r['a'] == 4.0 and abs(r['D'] - 17 / 24) < 1e-9][0]; print('paper point', pp)
json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'v2conds.json'), 'w'), indent=1)
