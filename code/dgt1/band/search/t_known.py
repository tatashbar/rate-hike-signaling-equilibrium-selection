import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))  # sibling modules
# Reproduce: central pools at the project's points; double-Riley (real); Riley-bottom; the 'outside band' counterexample.
import numpy as np, bandlib as bl, gen, json, sys
out = []
def run(P, tag):
    ev = bl.evaluate(P, n=2001, k=12, nout=10); bc = bl.band_check(P) if ev.get('status') != 'IC-fail' else None
    js = bl.jump_P(P); rec = dict(tag=tag, **ev, band=bc, jumps=js, pieces=[(p[0], round(p[1], 5), round(p[2], 5)) for p in P.pieces])
    print(json.dumps(rec, default=float)); sys.stdout.flush(); out.append(rec)
for (B, C, a) in [(1.6, .1, 1.), (2.5, .3, 3.)]:
    g = bl.G(B, C, a)
    for (rp, mp) in [(0, 0), (0.05, 0.02), (-0.1, 0.05)]:
        for P in gen.single_pool(g, -1., 1., rp, mp, 'riley', 'riley'): run(P, f'central {B,C,a} rp={rp} mp={mp}')
for (B, C, a) in [(1.15, .05, 1.), (1.6, .1, 10.)]:
    g = bl.G(B, C, a); run(gen.double_riley(g, -1., 1.), f'double-Riley {B,C,a}'); run(gen.double_riley(g, -.3, 1.), f'double-Riley {B,C,a} lo=-.3')
g = bl.G(1.6, .1, 1.); P = gen.riley_one(g, -0.05, 1., 'top'); print('Riley-top exists on [-.05,1]:', P is not None)
if P: run(P, 'Riley-top (1.6,.1,1) [-.05,1]')
g = bl.G(2.3231, 0.3699, 0.1657)
for P in gen.single_pool(g, -1., 1., -0.5, -1/3, 'riley', 'riley'): run(P, 'outside-band counterexample')
json.dump(out, open('t_known.json', 'w'), default=float)
