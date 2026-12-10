"""D1 test of one built profile: global IC on the grid, PBE and D1 deterrence at off-path rates
(gaps of the on-path rate set and beyond its range), with the exact gain intervals of d1lib."""
import numpy as np
from d1lib import check_profile, Lfun

def offpath(r, n_gap=30, pad=3.0, n_out=40):
    rs = np.unique(np.round(r, 12))
    d = np.diff(rs)
    tol = 30 * np.median(d[d > 0]) if (d > 0).any() else 1e-9
    out = list(np.linspace(rs[0] - pad, rs[0], n_out, endpoint=False)) + list(np.linspace(rs[-1], rs[-1] + pad, n_out + 1)[1:])
    out += list(np.linspace(rs[0] - 0.02, rs[0], 10, endpoint=False)) + list(np.linspace(rs[-1], rs[-1] + 0.02, 11)[1:])
    gaps = [(x, y) for x, y in zip(rs[:-1], rs[1:]) if y - x > tol]
    for x, y in gaps:
        out += list(np.linspace(x, y, n_gap + 2)[1:-1])
    return np.array(out), gaps

def d1_check(B, C, a, z, r, m, lo, hi, n_gap=30):
    rates, gaps = offpath(r, n_gap=n_gap)
    res = check_profile(B, C, a, z, r, m, lo, hi, rates)
    return dict(ic=res['ic'], n_rates=len(rates), n_gaps=len(gaps),
                pbe_fail=len(res['pbe_fail']), d1_fail=len(res['d1_fail']), d1_fail_rates=res['d1_fail'])
