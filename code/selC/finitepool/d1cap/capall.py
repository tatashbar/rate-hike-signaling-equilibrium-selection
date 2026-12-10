"""For every point of the computed linear branch (the parameter points of `paper_params` in `noselC_scan.py`), the D1 cap of Proposition topgap:
uniform prior -> largest relative pool width s_bar and the start deficit there; any prior -> sup of delta_b over
pools (x1, x2) in units of the pool belief; ratio bound delta/(B - delta) on inflation rise per unit rate along the
stretch (Prop stretchbound, rate form); and the three parameter conditions of Proposition lowside."""
import sys, os, json, mpmath as mp
sys.dont_write_bytecode = True
import sys as _s, os as _o; _s.path[:0] = [_o.path.dirname(_o.path.abspath(__file__)), _o.path.join(_o.path.dirname(_o.path.abspath(__file__)), '..')]  # own folder and code/selC/finitepool
from noselC_scan import paper_params
from necD1 import setup
from topgap import fam
from capscan import parts, delta
mp.mp.dps = 30
def passes(p, x1, x2):
    f = fam(p, x1, x2)
    return f if (f is not None and f['z1'] > 0 and f['rb'] <= max(parts(p, f))) else None
def x2star(p, x1, hi=mp.mpf('1.6')):
    lo = mp.mpf(1) + mp.mpf(10)**-12
    if passes(p, x1, lo) is None: return None
    if passes(p, x1, hi) is not None: return hi
    for _ in range(70):
        mid = (lo + hi) / 2
        if passes(p, x1, mid) is not None: lo = mid
        else: hi = mid
    return lo
def dstar(p, x1):
    x2 = x2star(p, x1)
    if x2 is None: return mp.mpf(-10), None
    f = passes(p, x1, x2); return delta(p, f), (x2, f)
def run(Dv, Cv, av):
    p = setup(Dv, Cv, av); B = p['B']; out = dict(D=float(Dv), C=float(Cv), a=float(av))
    lo, hi = mp.mpf('0.001'), mp.mpf('0.3')
    if passes(p, 1 - lo, 1 + lo) is None: out['uniform'] = None
    else:
        for _ in range(70):
            s = (lo + hi) / 2
            if passes(p, 1 - s, 1 + s) is not None: lo = s
            else: hi = s
        f = passes(p, 1 - lo, 1 + lo); d = delta(p, f)
        out['uniform'] = dict(s_bar=float(lo), vb_minus_1=float(f['vb'] - 1), delta_b=float(d), backfires=bool(f['vb'] > 1))
    # any prior: golden-section on x1 in [0.5, 1] for the max of delta at x2*(x1), after a coarse grid
    grid = [mp.mpf(1) - mp.mpf(k) / 400 for k in range(0, 201)]
    vals = [(dstar(p, x)[0], x) for x in grid]
    d0, x0 = max(vals)
    a_, b_ = max(x0 - mp.mpf(1) / 400, mp.mpf('0.5')), min(x0 + mp.mpf(1) / 400, mp.mpf(1))
    g = (mp.sqrt(5) - 1) / 2
    for _ in range(60):
        c_, d_ = b_ - g * (b_ - a_), a_ + g * (b_ - a_)
        if dstar(p, c_)[0] > dstar(p, d_)[0]: b_ = d_
        else: a_ = c_
    x1 = (a_ + b_) / 2; dm, (x2, f) = dstar(p, x1)
    out['any_prior'] = dict(sup_delta_b=float(dm), x1=float(x1), x2=float(x2), vb_minus_1=float(f['vb'] - 1),
                            ratio_bound=float(dm / (B - dm)) if dm > 0 else 0.0)
    D, C, a, u0, up = p['D'], p['C'], p['a'], p['u0'], p['up']
    out['lowside_conditions'] = dict(c1=float(2 * (u0 - D) - C), c2=float((2 * u0 - D) - (up + 2 * C * (up - D) / D)),
                                     c3=float(2 * (u0 - D) - a * C * C / B))
    return out
if __name__ == '__main__':
    res = []
    for rho, a, D, C in paper_params():
        Dm = mp.mpf(D); Cm = mp.mpf(C)
        if rho == 0.5 and a == 4.0 and abs(D - 17/24) < 1e-9: Dm, Cm = mp.mpf(17) / 24, mp.mpf(55) / 432
        o = run(Dm, Cm, mp.mpf(a)); o['rho'] = rho; res.append(o)
        print(json.dumps(o), flush=True)
    json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'capall.json'), 'w'), indent=1)
