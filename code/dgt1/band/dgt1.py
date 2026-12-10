# Part 4: D > 1.  Construct non-linear separating profiles anchored at full-information (Riley) points and verify
# that they are PBE satisfying D1 (exhaustive on-path deviations on a fine grid, exact D1 interval test at
# off-path rates).  Run: python3 dgt1.py
import numpy as np
from scipy.integrate import solve_ivp
from common import Game, onpath_ic, d1_test


def riley_half(g, zend, smax=200.0, stop_kB=False, zstop=None):
    """Orbit through the Riley point (cFI*zend, zend), followed in the direction in which play is increasing
    towards the interior (backward field time).  Returns sampled (r, m) ordered by m increasing, and events."""
    x0 = [g.cFI*zend, zend]
    f = lambda s, x: [-v for v in g.field(s, x)]
    ev_orig = lambda s, x: np.hypot(*x) - 1e-12*abs(zend); ev_orig.terminal = True
    ev_kB = lambda s, x: g.B*x[1] - x[0]     # zero inflation P = Bm - r (P < 0 until k reaches 1/B on r > 0)
    ev_kB.terminal = stop_kB; ev_kB.direction = 1
    ev_z = lambda s, x: x[1] - (zstop if zstop is not None else 1e300); ev_z.terminal = True
    sol = solve_ivp(f, (0, smax), x0, events=[ev_orig, ev_kB, ev_z], rtol=1e-12, atol=1e-15, dense_output=True)
    return sol


def sample(sol, n=40000):
    s = np.concatenate([np.linspace(0, sol.t[-1], n), np.geomspace(1e-12, sol.t[-1], n)])
    s = np.unique(s)
    r, m = sol.sol(s)
    return r, m


def build_profile(g, lo, hi, kind):
    """kind = 'double' (Riley at both ends, through the origin; real eigenvalues) or
    'bottom' (Riley at lo, increasing up to hi; complex eigenvalues)."""
    if kind == 'double':
        su = riley_half(g, hi); sl = riley_half(g, lo)
        ru, mu = sample(su); rl, ml = sample(sl)
        r = np.r_[rl, 0.0, ru]; m = np.r_[ml, 0.0, mu]
    else:
        sb = riley_half(g, lo, zstop=hi)
        r, m = sample(sb)
    o = np.argsort(m); r, m = r[o], m[o]
    keep = (m >= lo - 1e-15) & (m <= hi + 1e-15)
    return r[keep], m[keep]


def check_profile(g, lo, hi, r, m, nz=3001, nrate=400):
    zs = np.linspace(lo, hi, nz)
    rz = np.interp(zs, m, r)
    # exact end points
    rz[0] = np.interp(lo, m, r); rz[-1] = np.interp(hi, m, r)
    viol, U = onpath_ic(g, zs, rz, zs)
    # r' >= C along the profile (finite differences on the dense orbit sample)
    dr = np.diff(r); dm = np.diff(m)
    good = dm > 1e-14
    minslope = np.min(dr[good]/dm[good])
    # off-path rates: below and above the range (no gaps in a continuous separating profile)
    span = rz[-1] - rz[0]
    below = rz[0] - span*np.geomspace(1e-6, 3.0, nrate//2)
    above = rz[-1] + span*np.geomspace(1e-6, 3.0, nrate//2)
    fails = []; maxgain_at_D1 = -np.inf
    for rp in np.r_[below, above]:
        res = d1_test(g, zs, U, rp, lo, hi)
        if not res['deterred']:
            fails.append((rp, res['surv'], res['best']))
        if res['best'] is not None:
            maxgain_at_D1 = max(maxgain_at_D1, res['best'][1])
    # D1 support check: the survivors at off-path rates are the end type
    return dict(onpath_violation=viol, min_rprime_minus_C=minslope - g.C, n_offpath_fail=len(fails),
                max_gain_under_best_D1_belief=maxgain_at_D1, rlo=rz[0], rhi=rz[-1],
                top_test=rz[-1] - g.cFI*hi, bottom_test=g.cFI*lo - rz[0], fails=fails[:3])


import sys


def partA():
    print('=== (A) real eigenvalues, D>1: double-Riley profile through the origin ===')
    rows = []
    for B in [1.15, 1.3, 1.6, 2.5]:
        for C in [0.05, 0.1, 0.3, 1.0]:
            D = B - C
            if D <= 1: continue
            for a in [0.1, 0.3, 1.0, 3.0, 10.0, 4*D*(D - 1)*1.001]:
                if a < 4*D*(D - 1) or a > 10.0 + 1e-9: continue
                g = Game(B, C, a)
                for (lo, hi) in [(-1, 1), (-0.3, 1), (-1, 0.25)]:
                    r, m = build_profile(g, lo, hi, 'double')
                    res = check_profile(g, lo, hi, r, m)
                    rows.append((B, C, a, lo, hi, res))
                    print(f"B={B} C={C} a={a:.4g} D={D:.3g} I=[{lo},{hi}]  onpathviol={res['onpath_violation']:.2e} "
                          f"min(r'-C)={res['min_rprime_minus_C']:.3g} offpath D1 fails={res['n_offpath_fail']} "
                          f"maxgain@D1={res['max_gain_under_best_D1_belief']:.2e} top={res['top_test']:.1e} "
                          f"bottom={res['bottom_test']:.1e}")


def partB():
    print('=== (B) complex eigenvalues, D>1: Riley-bottom branch; lambda = z*/|lo| where it meets r = Bm ===')
    for B in [1.2, 1.6, 2.5, 4.0]:
        for C in [0.05, 0.3, 1.0]:
            D = B - C
            if D <= 1: continue
            for fa in [0.05, 0.3, 0.9]:
                a = fa*4*D*(D - 1)
                if not (0.1 <= a <= 10): continue
                g = Game(B, C, a)
                sol = riley_half(g, -1.0, stop_kB=True)
                if len(sol.t_events[1]):
                    zst = sol.y_events[1][0][1]
                else:
                    zst = np.nan
                line = f"B={B} C={C} a={a:.3g} D={D:.3g}: lambda = {zst:.5g}"
                if np.isfinite(zst) and zst > 0:
                    for hi in [0.5*zst, 0.999*zst]:
                        r, m = build_profile(g, -1.0, hi, 'bottom')
                        res = check_profile(g, -1.0, hi, r, m)
                        line += (f" | hi={hi:.3g}: viol={res['onpath_violation']:.1e} min(r'-C)={res['min_rprime_minus_C']:.2g}"
                                 f" D1fails={res['n_offpath_fail']} top={res['top_test']:.2g} bot={res['bottom_test']:.1e}")
                    # beyond z*: top test passes but r' < C just below hi -> global IC fails
                    hi = 1.2*zst
                    r, m = build_profile(g, -1.0, hi, 'bottom')
                    res = check_profile(g, -1.0, hi, r, m)
                    line += f" | hi=1.2z*: viol={res['onpath_violation']:.1e} min(r'-C)={res['min_rprime_minus_C']:.2g}"
                print(line)


if __name__ == '__main__':
    which = sys.argv[1] if len(sys.argv) > 1 else 'AB'
    if 'A' in which: partA()
    if 'B' in which: partB()
