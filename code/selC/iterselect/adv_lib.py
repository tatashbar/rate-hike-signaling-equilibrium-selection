"""Flexible profile builder for the adversarial search. Pieces, left to right from lo:
 ('ray', x_end, u)          w = u z  (first piece only)
 ('pool', x_end, mean, root)
 ('branch', x_end, 'up'|'low')   local-IC branch starting at x from U(x) (root choice)
 ('jump', x_end)            at x: jump from the left separated play (w_L, x) to w_R = 2 u0 x - w_L, then Up branch
Returns arrays and the list of discontinuities with left/right plays."""
import numpy as np
from scipy.integrate import solve_ivp
import sys; import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); sys.path[:0] = [_HERE, _os.path.join(_HERE, '..')]
from mp_lib import roots, quad_roots
class Prof:
    def __init__(self, D, C, a, pieces, lo=-1.0, hi=1.0, start=None):
        self.D, self.C, self.a, self.B, self.lo, self.hi = D, C, a, D + C, lo, hi
        self.um, self.u0f, self.up = roots(D, a); self.u0 = (D + a)/(1 + a)
        self.segs, self.bnd = [], []
        self.start = start
        self.ok = self._build(pieces)
    def F(self, z, w, m): return (self.D*m - w)**2 + self.a*(z - w)**2
    def _branch(self, x, x1, w0):
        D, a = self.D, self.a
        f = lambda z, w: [D*(D*z - w[0])/((D*z - w[0]) + a*(z - w[0]))]
        ev = lambda z, w: (D*z - w[0]) + a*(z - w[0]); ev.terminal = True
        so = solve_ivp(f, [x, x1], [w0], dense_output=True, method='DOP853', rtol=1e-11, atol=1e-13, events=ev)
        if so.status != 0: return None
        zz = np.linspace(x, x1, 50); ww = so.sol(zz)[0]
        if np.any(np.diff(ww + self.C*zz) < -1e-12): return None
        return so.sol
    def _build(self, pieces):
        x, left = (self.lo, None) if self.start is None else self.start
        for pc in pieces:
            kind, x1 = pc[0], pc[1]
            if not (x < x1 <= self.hi + 1e-15): return False
            if kind == 'ray':
                if left is not None: return False
                u = pc[2]; self.segs.append(('ray', x, x1, u)); left = (u*x1, x1)
            elif kind == 'pool':
                mean, proot = pc[2], (pc[3] if len(pc) > 3 else 'hi')
                if not (x < mean < x1) or left is None: return False
                rr = quad_roots(mean, x, self.F(x, *left), self.D, self.a)
                if rr is None: return False
                v = rr[1] if proot == 'hi' else rr[0]
                if v + self.C*mean <= left[0] + self.C*left[1] + 1e-13: return False
                self.bnd.append(dict(x=x, left=left, right=(v, mean))); self.segs.append(('pool', x, x1, (v, mean))); left = (v, mean)
            elif kind in ('branch', 'jump'):
                if kind == 'branch':
                    rr = quad_roots(x, x, self.F(x, *left), self.D, self.a)
                    if rr is None: return False
                    w0 = rr[1] if pc[2] == 'up' else rr[0]
                else:
                    if abs(left[1] - x) > 1e-12: return False
                    w0 = 2*self.u0*x - left[0]
                if w0 + self.C*x < left[0] + self.C*left[1] - 1e-13: return False
                sol = self._branch(x, x1, w0)
                if sol is None: return False
                if w0 + self.C*x > left[0] + self.C*left[1] + 1e-13: self.bnd.append(dict(x=x, left=left, right=(w0, x)))
                self.segs.append(('branch', x, x1, sol)); left = (float(sol(x1)[0]), x1)
            x = x1
        return abs(x - self.hi) < 1e-12
    def wm(self, zs):
        w = np.empty_like(zs); m = np.empty_like(zs)
        for kind, x0, x1, dat in self.segs:
            sel = (zs >= x0) & (zs <= x1)
            if not sel.any(): continue
            if kind == 'ray': w[sel] = dat*zs[sel]; m[sel] = zs[sel]
            elif kind == 'pool': w[sel] = dat[0]; m[sel] = dat[1]
            else: w[sel] = dat(zs[sel])[0]; m[sel] = zs[sel]
        return w, m
    def grid(self, n=3001, nb=80):
        zs = [np.linspace(self.lo, self.hi, n)]
        for b in self.bnd:
            x = b['x']; zs += [x - np.geomspace(1e-10, 2e-2, nb), x + np.geomspace(1e-10, 2e-2, nb), [x]]
        for kind, x0, x1, dat in self.segs:
            if kind == 'pool': zs.append(np.linspace(x0, x1, 151))
        zs = np.unique(np.concatenate(zs)); zs = zs[(zs >= self.lo) & (zs <= self.hi)]
        w, m = self.wm(zs)
        for b in self.bnd:
            i = np.argmin(abs(zs - b['x'])); w[i], m[i] = b['right']
        return zs, w, m, self.F(zs, w, m)
    def gaps(self):
        return [(b['left'][0] + self.C*b['left'][1], b['right'][0] + self.C*b['right'][1], b['x']) for b in self.bnd]
    def range_rates(self, zs, w, m):
        r = w + self.C*m; return r.min(), r.max()

class Prof2:
    """Two-sided profile: core ray w = u z on [-x1, x2]; 'up' pieces from x2 to hi; 'down' pieces built in mirrored
    coordinates (z -> -z, w -> -w) from x1 to -lo.  Model is symmetric under (z, r) -> (-z, -r)."""
    def __init__(self, D, C, a, u, x1, x2, up, down, lo=-1.0, hi=1.0):
        self.D, self.C, self.a, self.B, self.lo, self.hi, self.u = D, C, a, D + C, lo, hi, u
        self.x1, self.x2 = x1, x2
        self.U_ = Prof(D, C, a, up, x2, hi, start=(x2, (u*x2, x2))) if up else None
        self.L_ = Prof(D, C, a, down, x1, -lo, start=(x1, (u*x1, x1))) if down else None
        self.ok = (self.U_ is None or self.U_.ok) and (self.L_ is None or self.L_.ok) and (up or abs(x2-hi)<1e-12) and (down or abs(x1+lo)<1e-12)
        self.bnd = []
        if self.ok:
            if self.L_ is not None:
                for b in reversed(self.L_.bnd):
                    self.bnd.append(dict(x=-b['x'], left=(-b['right'][0], -b['right'][1]), right=(-b['left'][0], -b['left'][1])))
            if self.U_ is not None: self.bnd += self.U_.bnd
    def F(self, z, w, m): return (self.D*m - w)**2 + self.a*(z - w)**2
    def wm(self, zs):
        w = self.u*zs.copy(); m = zs.copy()
        if self.U_ is not None:
            s = zs > self.x2
            if s.any(): w[s], m[s] = self.U_.wm(zs[s])
        if self.L_ is not None:
            s = zs < -self.x1
            if s.any(): ww, mm = self.L_.wm(-zs[s]); w[s], m[s] = -ww, -mm
        return w, m
    def segs_pool(self):
        out = []
        if self.U_ is not None: out += [(x0, x1) for k, x0, x1, d in self.U_.segs if k == 'pool']
        if self.L_ is not None: out += [(-x1, -x0) for k, x0, x1, d in self.L_.segs if k == 'pool']
        return out
    def grid(self, n=3001, nb=60):
        zs = [np.linspace(self.lo, self.hi, n)]
        for b in self.bnd:
            x = b['x']; zs += [x - np.geomspace(1e-10, 2e-2, nb), x + np.geomspace(1e-10, 2e-2, nb), [x]]
        for x0, x1 in self.segs_pool(): zs.append(np.linspace(x0, x1, 151))
        zs = np.unique(np.concatenate(zs)); zs = zs[(zs >= self.lo) & (zs <= self.hi)]
        w, m = self.wm(zs)
        for b in self.bnd:
            i = np.argmin(abs(zs - b['x']))
            # on-path at the point itself: whichever side it belongs to (right for x>0 boundary built upward)
            w[i], m[i] = b['right'] if b['x'] > 0 else b['left']
        return zs, w, m, self.F(zs, w, m)
    def gaps(self):
        return [(b['left'][0] + self.C*b['left'][1], b['right'][0] + self.C*b['right'][1], b['x']) for b in self.bnd]
