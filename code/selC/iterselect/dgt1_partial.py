# Part 4: D > 1, complex eigenvalues (a < 4D(D-1)), symmetric interval [-1,1], uniform prior.
# Candidate: central pool [-z2, z2] at r = 0 (belief 0) and separating tails on [z2, 1] and [-1, -z2].
# Continuity of U at z2: L(rho z2, z2, z2) = a z2^2.  Tail = local-IC orbit from (rho z2, z2) upwards.
#   type (i):  rho >= B (k(z2) <= 1/B): tail admissible up to the first type z_top where k = 1/B; need 1 <= z_top.
#   type (ii): rho < cFI (k(z2) > k0): tail rises to a Riley point; need it at exactly z = 1 (pins z2).
# Each candidate is then checked exhaustively: on-path IC on a fine grid, r' >= C, exact D1 at off-path rates
# (the gaps (0, r(z2)), (r(-z2), 0) and outside the range).  Run: python3 dgt1_partial.py
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from common import Game, onpath_ic, d1_test


def roots_rho(g):
    # (B - rho)^2 + a (1 + C - rho)^2 = a
    A2 = 1 + g.a; A1 = -2*(g.B + g.a*(1 + g.C)); A0 = g.B**2 + g.a*(1 + g.C)**2 - g.a
    d = A1*A1 - 4*A2*A0
    if d < 0: return []
    return [(-A1 - np.sqrt(d))/(2*A2), (-A1 + np.sqrt(d))/(2*A2)]


def tail(g, z2, rho, zmax=50.0):
    """orbit upward from (rho z2, z2); stop at the first zero-inflation point (k = 1/B), Riley point or z = zmax"""
    x0 = [rho*z2, z2]
    # direction of increasing m: sign of mdot at x0
    sgn = np.sign((1 + g.a)*(g.cFI*z2 - rho*z2))
    f = lambda s, x: [sgn*v for v in g.field(s, x)]
    ev_P = lambda s, x: g.B*x[1] - x[0]; ev_P.terminal = True
    ev_R = lambda s, x: g.cFI*x[1] - x[0]; ev_R.terminal = True
    ev_z = lambda s, x: x[1] - zmax; ev_z.terminal = True
    # the start may sit on P = 0 or r = rFI exactly; integrate a tiny step first
    sol = solve_ivp(f, (0, 100), x0, events=[ev_P, ev_R, ev_z], rtol=1e-12, atol=1e-15, dense_output=True,
                    first_step=1e-9)
    return sol


def build(g, z2, rho, kind):
    sol = tail(g, z2, rho)
    s = np.unique(np.r_[np.linspace(0, sol.t[-1], 20000), np.geomspace(1e-10, sol.t[-1], 20000),
                        sol.t[-1] - np.geomspace(1e-12, sol.t[-1], 20000)])
    r, m = sol.sol(s)
    if kind == 'ii':           # end exactly at the Riley point, rescaled so that it sits at z = 1
        rR, mR = sol.y_events[1][0]
        r, m = np.r_[r[m < mR], rR]/mR, np.r_[m[m < mR], mR]/mR
    keep = m <= 1.0 + 1e-14
    r, m = r[keep], m[keep]
    return r, m, sol


def check(g, z2, r_t, m_t, nz=4001, nrate=300):
    zs = np.linspace(-1, 1, nz)
    inpool = np.abs(zs) < z2
    up = zs >= z2; dn = zs <= -z2
    rz = np.zeros_like(zs); mz = np.zeros_like(zs)
    rz[up] = np.interp(zs[up], m_t, r_t); mz[up] = zs[up]
    rz[dn] = -np.interp(-zs[dn], m_t, r_t); mz[dn] = zs[dn]
    viol, U = onpath_ic(g, zs, rz, mz)
    r2 = np.interp(z2, m_t, r_t); rtop = np.interp(1.0, m_t, r_t)
    gap = np.r_[np.linspace(0, r2, nrate)[1:-1]]
    out = rtop + (rtop + 1)*np.geomspace(1e-6, 2, nrate//2)
    rates = np.r_[gap, -gap, out, -out]
    fails = []
    for rp in rates:
        res = d1_test(g, zs, U, rp, -1.0, 1.0)
        if not res['deterred']:
            fails.append((rp, res['surv'], res['best']))
    dr = np.diff(r_t); dm = np.diff(m_t); ok = dm > 1e-13
    return viol, np.min(dr[ok]/dm[ok]) - g.C, fails, r2, rtop


if __name__ == '__main__':
    import sys
    pts = [(1.6, 0.1, 1.0), (1.6, 0.1, 0.3), (1.3, 0.1, 0.3), (2.5, 0.05, 1.5), (2.5, 0.3, 3.0),
           (1.8, 0.5, 0.5), (2.2, 0.1, 2.0), (1.4, 0.2, 0.2), (3.0, 0.5, 4.0), (1.15, 0.05, 0.2),
           # real-eigenvalue points (a >= 4D(D-1)), where the double-Riley profile also exists:
           (1.15, 0.05, 1.0), (1.3, 0.1, 3.0), (1.6, 0.1, 10.0)]
    for (B, C, a) in pts:
        g = Game(B, C, a); D = g.D
        print('real eigenvalues' if a >= 4*D*(D - 1) else 'complex eigenvalues', end=': ')
        rr = roots_rho(g)
        print(f"B={B} C={C} a={a} D={D:.3g}  (D-1)^2<1+a: {(D-1)**2 < 1 + a}  rho roots={np.round(rr,4)}  B={B} cFI={g.cFI:.4f}")
        for rho in rr:
            if rho >= B - 1e-12:
                sol = tail(g, 1.0, rho)
                ztop = sol.y[1, -1] if len(sol.t_events[0]) else np.inf      # first P = 0 point, z2 = 1 scale
                if not np.isfinite(ztop) or ztop <= 1:
                    print(f"   type (i) rho={rho:.4f}: tail stops at z_top/z2={ztop:.4g} -> infeasible"); continue
                for z2 in [1/ztop*1.0001, (1/ztop + 1)/2, 0.95]:
                    if z2 >= 1: continue
                    r_t, m_t, _ = build(g, z2, rho, 'i')
                    viol, mins, fails, r2, rtop = check(g, z2, r_t, m_t)
                    print(f"   type (i) rho={rho:.4f} z2={z2:.4f} (needs z2>={1/ztop:.4f}): onpath viol={viol:.2e} "
                          f"min(r'-C)={mins:.3g} D1 fails={len(fails)}" + (f" first {fails[0][0]:.4f} surv={fails[0][1]} best={fails[0][2]}" if fails else ''))
            elif rho < g.cFI:
                sol = tail(g, 1.0, rho)
                if len(sol.t_events[1]):
                    zR = sol.y_events[1][0][1]          # Riley point for z2 = 1
                    z2 = 1/zR
                    if z2 >= 1: print(f"   type (ii) rho={rho:.4f}: Riley at {zR:.4g}<=z2 -> infeasible"); continue
                    r_t, m_t, _ = build(g, 1.0, rho, 'ii')     # built at scale z2=1, rescaled to end at z=1
                    viol, mins, fails, r2, rtop = check(g, z2, r_t, m_t)
                    print(f"   type (ii) rho={rho:.4f} z2={z2:.4f}: onpath viol={viol:.2e} min(r'-C)={mins:.3g} "
                          f"top test={rtop - g.cFI:.2e} D1 fails={len(fails)}" + (f" first {fails[0][0]:.4f} surv={fails[0][1]} best={fails[0][2]}" if fails else ''))
                else:
                    print(f"   type (ii) rho={rho:.4f}: no Riley point (stopped: {sol.message})")
            else:
                print(f"   rho={rho:.4f} in (cFI,B): tail has r'<C at start -> not globally IC")
