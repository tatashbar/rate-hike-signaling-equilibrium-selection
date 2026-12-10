"""D>1 toolkit. Game from fiscal/code_B/common.py. Separating play lies on orbits of x' = A x, x = (r, m).
Tail from a start (r0, z0), z0>0, r0 < cFI z0 (k0 = z0/r0 > 1/cFI), followed forward in field time until the Riley point
r = cFI m (if reached). Lower tails by the symmetry (r, m, z) -> (-r, -m, -z)."""
import sys, numpy as np, warnings; warnings.filterwarnings('ignore')
import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); sys.path[:0] = [_HERE, _os.path.join(_HERE, '..', '..', 'selC', 'iterselect')]
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from common import Game, onpath_ic, d1_test
from iterd1 import iterate, best_deterrence
def riley_scale(g, k):
    """For a start (r0,z0)=(1/k, 1)*z0 with k > k0: z at which the forward orbit hits the Riley ray, per unit z0
    (None if it never does, or if m stops increasing first)."""
    x0 = [1.0/k, 1.0]
    ev = lambda s, x: g.cFI*x[1] - x[0]; ev.terminal = True; ev.direction = -1
    ev2 = lambda s, x: x[1]; ev2.terminal = True
    ev3 = lambda s, x: abs(x[0]) + abs(x[1]) - 1e4; ev3.terminal = True
    so = solve_ivp(g.field, (0, 200), x0, events=[ev, ev2, ev3], rtol=1e-12, atol=1e-14, dense_output=True)
    if len(so.t_events[0]) == 0: return None, so
    return so.y_events[0][0][1], so
def tail_arrays(g, r0, z0, n=4000):
    k = z0/r0 if r0 != 0 else np.inf
    zR, so = riley_scale(g, k)
    if zR is None: return None
    t_end = so.t_events[0][0]
    s = np.unique(np.r_[np.linspace(0, t_end, n), t_end - np.geomspace(1e-13, t_end, n), np.geomspace(1e-13, t_end, n)])
    r, m = so.sol(s); r, m = r*z0, m*z0
    sel = m < zR*z0*(1 - 1e-13); r = np.r_[r[sel], g.cFI*zR*z0]; m = np.r_[m[sel], zR*z0]
    o = np.argsort(m); r, m = r[o], m[o]; keep = np.r_[True, np.diff(m) > 1e-15]; r, m = r[keep], m[keep]
    if np.any(np.diff(r) < -1e-12): return None
    return r, m
def start_roots(g, z0, Ut):
    """r with L(r, z0, z0) = Ut."""
    B, C, a = g.B, g.C, g.a
    A2 = 1 + a; A1 = -2*(B*z0 + a*(1 + C)*z0); A0 = (B*z0)**2 + a*((1 + C)*z0)**2 - Ut
    d = A1*A1 - 4*A2*A0
    if d < 0: return []
    s = np.sqrt(d); return [(-A1 - s)/(2*A2), (-A1 + s)/(2*A2)]
def upper_end(g, rp, mp, zb, root):
    """Given the pool play (rp, mp) and the pool's top type zb>0: tail start and its Riley end (in z)."""
    rr = start_roots(g, zb, g.L(rp, mp, zb))
    if not rr: return None
    rb = rr[0] if root == 'lo' else rr[1]
    if rb <= rp or rb >= g.cFI*zb or rb <= 0: return None
    zR, _ = riley_scale(g, zb/rb)
    return None if zR is None else (rb, zR*zb)
def solve_end(g, rp, mp, hi, root, zmin, zmax, n=60):
    """Find pool top zb in (zmin, zmax) with Riley end exactly at hi. Returns list of (zb, rb)."""
    zz = np.geomspace(zmin, zmax, n); vals = []
    for z in zz:
        e = upper_end(g, rp, mp, z, root); vals.append(np.nan if e is None else e[1] - hi)
    vals = np.array(vals); out = []
    for i in range(n - 1):
        if np.isfinite(vals[i]) and np.isfinite(vals[i+1]) and vals[i]*vals[i+1] < 0:
            f = lambda z: (lambda e: np.nan if e is None else e[1] - hi)(upper_end(g, rp, mp, z, root))
            try:
                zb = brentq(f, zz[i], zz[i+1], xtol=1e-14); out.append((zb, upper_end(g, rp, mp, zb, root)[0]))
            except Exception: pass
    return out
class CPT:
    """Central pool [za, zb] (za<0<zb unless stated), play (rp, mp), Riley-ended tails above and below."""
    def __init__(self, g, lo, hi, rp, mp, za, ra, zb, rb):
        self.g, self.lo, self.hi, self.rp, self.mp, self.za, self.zb, self.ra, self.rb = g, lo, hi, rp, mp, za, zb, ra, rb
        up = tail_arrays(g, rb, zb); dn = tail_arrays(g, -ra, -za)
        self.ok = up is not None and dn is not None
        if self.ok: self.up = up; self.dn = (-dn[0], -dn[1])
    def grid(self, n=4001, nb=150):
        zs = np.unique(np.r_[np.linspace(self.lo, self.hi, n), self.zb + np.geomspace(1e-10, 1e-2, nb), self.za - np.geomspace(1e-10, 1e-2, nb),
                             self.zb - np.geomspace(1e-10, 1e-2, nb), self.za + np.geomspace(1e-10, 1e-2, nb), self.za, self.zb])
        zs = zs[(zs >= self.lo) & (zs <= self.hi)]
        r = np.full_like(zs, self.rp); m = np.full_like(zs, self.mp)
        u = zs > self.zb; r[u] = np.interp(zs[u], self.up[1], self.up[0]); m[u] = zs[u]
        d = zs < self.za; r[d] = np.interp(zs[d], self.dn[1][::-1], self.dn[0][::-1]); m[d] = zs[d]
        return zs, r, m
    def gaps(self): return [(self.ra, self.rp), (self.rp, self.rb)]
    def range(self): return self.g.cFI*self.lo, self.g.cFI*self.hi
def rates(lo_r, hi_r, gaps, k=20, nout=30):
    g = np.r_[np.geomspace(1e-7, 0.5, k), 1 - np.geomspace(1e-7, 0.5, k)]
    out = [a + (b - a)*g for a, b in gaps]
    span = hi_r - lo_r; o = np.geomspace(1e-7, 3*span, nout); out += [hi_r + o, lo_r - o]
    return np.concatenate(out)
def evaluate(P, n=4001, k=20, nout=30, iter_k=10, tol=1e-11):
    g = P.g; zs, r, m = P.grid(n)
    viol, U = onpath_ic(g, zs, r, m)
    if viol > 1e-9: return dict(status='ic', viol=viol)
    lr, hr = r.min(), r.max()
    for x in rates(lr, hr, P.gaps(), k, nout):
        if not d1_test(g, zs, U, x, P.lo, P.hi)['deterred']: return dict(status='d1', rate=float(x))
    surv = 0; tot = 0
    for a_, b_ in P.gaps():
        for f in np.r_[np.geomspace(1e-6, 0.5, iter_k//2), 1 - np.geomspace(1e-6, 0.5, iter_k//2)]:
            x = a_ + (b_ - a_)*f; M, H = iterate(g.B, g.C, g.a, x, zs, U, P.lo, P.hi); gg, _ = best_deterrence(g.B, g.C, g.a, x, zs, U, M, nm=200)
            tot += 1; surv += gg <= 1e-13
    return dict(status='D1', iter_survives=(surv == tot), iter_ok_rates=f'{surv}/{tot}')
def backfire_stats(P):
    """inflation pi = B m - r on path. Backfire along tails: r' < B (pi rises with the rate). At the gaps: compare pi."""
    g = P.g; B = g.B
    ru, mu = P.up; rd, md = P.dn
    dr = np.diff(ru); dm = np.diff(mu); slope = dr/dm
    bf_up = mu[1:][slope < B]
    pi_pool = B*P.mp - P.rp; pi_b = B*P.zb - P.rb; pi_a = B*P.za - P.ra
    return dict(pool_infl=pi_pool, jump_up_backfires=bool(pi_b > pi_pool), jump_down_backfires=bool(pi_a < pi_pool),
                tail_up_backfire_to=float(bf_up.max()) if len(bf_up) else None, zb=P.zb)
