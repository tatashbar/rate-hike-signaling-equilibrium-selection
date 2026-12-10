import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))  # sibling modules
"""Strict re-test: uniform-prior end pool [-1,zb] + gamma_hi at (B,C,a)=(2.5,0.3,1) on [-1,1] (symmetric interval, uniform prior,
complex case with (D-1)^2<1+a, where the central pools of fiscal Prop 4.5 exist)."""
import json, numpy as np, bandlib as bl
from t_authpts import endpool_bot
from verify import dense
g = bl.G(2.5, 0.3, 1.0); lo, hi = -1.0, 1.0; GH = bl.gamma(g, hi)
for rp, target in [(-0.38, 0.5486), (-0.475, 0.2339)]:
    rp = [x for x in np.linspace(g.cFI*lo, g.cFI*hi, 41)[1:-1] if abs(x - rp) < 0.01][0]
    zb = min(endpool_bot(g, lo, hi, float(rp), GH), key=lambda z: abs(z - target))
    P = bl.Profile(g, lo, hi, [('pool', lo, zb, float(rp), (lo + zb)/2), ('sep', zb, hi, GH)], name='endpool-bot-uniform')
    res = dense(P, n=6001, kg=120, kout=150, crits=('D1', 'D2', 'NWBR'))
    print(json.dumps(dict(rp=float(rp), zb=zb, mp=(lo + zb)/2, kappa=g.kappa, P_pool=g.B*(lo + zb)/2 - rp, jumps=bl.jump_P(P), band=bl.band_check(P), **res), default=float), flush=True)
