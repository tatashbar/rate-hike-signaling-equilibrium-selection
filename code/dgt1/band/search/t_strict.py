import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))  # sibling modules
"""Strict re-test of two uniform-prior end pools at (2.3231,0.3699,0.1657) on [-1,1]: fine grid, many rates, D1/D2/NWBR."""
import json, numpy as np, bandlib as bl
from t_authpts import endpool_bot
from verify import dense
g = bl.G(2.3231, 0.3699, 0.1657); lo, hi = -1.0, 1.0; GH = bl.gamma(g, hi)
for rp, target in [(-0.8750424397357812, 0.006968297083758019), (-1.2031833546366992, -0.058025447734467175)]:
    zb = min(endpool_bot(g, lo, hi, rp, GH), key=lambda z: abs(z - target))
    P = bl.Profile(g, lo, hi, [('pool', lo, zb, rp, (lo + zb)/2), ('sep', zb, hi, GH)], name='endpool-bot-uniform')
    res = dense(P, n=6001, kg=120, kout=150, crits=('D1', 'D2', 'NWBR'))
    js = bl.jump_P(P)
    print(json.dumps(dict(rp=rp, zb=zb, mp=(lo + zb)/2, kappa=g.kappa, P_pool=g.B*(lo + zb)/2 - rp, jumps=js, **res), default=float), flush=True)
