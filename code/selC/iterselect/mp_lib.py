"""Profiles with several pools for G(B,C,a): build, IC check, D1 check at every gap.
Model (as in the paper): L(r,m,z) = (B m - r)^2 + a (z + C m - r)^2 = (D m - v)^2 + a (z - v)^2, v = r - C m.
A profile is a list of pieces from lo to hi, built left to right from indifference at every boundary:
  ('conv', x_end)            w = u+ z (the conventional rule), from lo
  ('pool', x_end, mean)      pool from the current point to x_end, posterior mean `mean`; its net rate v solves the
                             left neighbour's indifference (root above w(x-))
  ('branch', x_end, root)    separated stretch with local IC  w' = D P/(P + aQ); its start w(x+) solves the left
                             neighbour's indifference at belief x ('up' = larger root, 'low' = smaller root)
Every boundary records an off-path gap of rates (r(x-), r(x+)). D1 uses the exact gain-interval test
(d1exact.d1_rate, the step-3 tool) and the single-deleter test (bc_lib.d1_ok)."""
import sys, numpy as np
from scipy.integrate import solve_ivp
import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); sys.path[:0] = [_HERE, _os.path.join(_HERE, '..')]  # d1exact.py is in code/selC/, bc_lib.py in this folder
from d1exact import d1_rate
from bc_lib import d1_ok

def roots(D, a):
    s = np.sqrt(a*(a + 4*D*(1 - D)))
    return ((2*D + a) - s)/(2*(1 + a)), (D + a)/(1 + a), ((2*D + a) + s)/(2*(1 + a))

def quad_roots(m, z, Ut, D, a):
    """v with (D m - v)^2 + a (z - v)^2 = Ut."""
    A2 = 1 + a; A1 = -2*(D*m + a*z); A0 = (D*m)**2 + a*z*z - Ut
    d = A1*A1 - 4*A2*A0
    if d < 0: return None
    s = np.sqrt(d); return (-A1 - s)/(2*A2), (-A1 + s)/(2*A2)

class Profile:
    def __init__(self, D, C, a, pieces, lo=-1.0, hi=1.0):
        self.D, self.C, self.a, self.B = D, C, a, D + C
        self.lo, self.hi = lo, hi
        self.um, self.u0, self.up = roots(D, a)
        self.segs = []      # (kind, x0, x1, data)
        self.bnd = []       # boundaries: dict(x, left=(w,m), right=(w,m))
        self.ok = self._build(pieces)

    def U_at(self, z, w, m):
        return (self.D*m - w)**2 + self.a*(z - w)**2

    def _build(self, pieces):
        D, a = self.D, self.a
        x = self.lo; left = None          # left = (w, m) of the on-path play just below x
        for pc in pieces:
            kind, x1 = pc[0], pc[1]
            if not (x < x1 <= self.hi + 1e-15): return False
            if kind == 'conv':
                if left is not None: return False
                self.segs.append(('conv', x, x1, None)); left = (self.up*x1, x1)
            elif kind == 'pool':
                mean = pc[2]; proot = pc[3] if len(pc) > 3 else 'hi'
                if not (x < mean < x1): return False
                Ux = self.U_at(x, *left) if left is not None else None
                if Ux is None: return False
                rr = quad_roots(mean, x, Ux, D, a)
                if rr is None: return False
                v = rr[1] if proot == 'hi' else rr[0]
                if v < left[0] - 1e-14: return False
                self.bnd.append(dict(x=x, left=left, right=(v, mean)))
                self.segs.append(('pool', x, x1, (v, mean))); left = (v, mean)
            elif kind == 'branch':
                root = pc[2]
                Ux = self.U_at(x, *left)
                rr = quad_roots(x, x, Ux, D, a)
                if rr is None: return False
                w0 = rr[1] if root == 'up' else rr[0]
                if w0 < left[0] - 1e-14: return False
                f = lambda z, w: [D*(D*z - w[0])/((D*z - w[0]) + a*(z - w[0]))]
                ev = lambda z, w: (D*z - w[0]) + a*(z - w[0]); ev.terminal = True
                so = solve_ivp(f, [x, x1], [w0], dense_output=True, method='DOP853', rtol=1e-12, atol=1e-14, events=ev)
                if so.status != 0: return False
                self.bnd.append(dict(x=x, left=left, right=(w0, x)))
                self.segs.append(('branch', x, x1, so.sol)); left = (float(so.sol(x1)[0]), x1)
            x = x1
        return abs(x - self.hi) < 1e-12

    def wm(self, zs):
        w = np.empty_like(zs); m = np.empty_like(zs)
        for kind, x0, x1, dat in self.segs:
            sel = (zs >= x0) & (zs <= x1)
            if kind == 'conv': w[sel] = self.up*zs[sel]; m[sel] = zs[sel]
            elif kind == 'pool': w[sel] = dat[0]; m[sel] = dat[1]
            else: w[sel] = dat(zs[sel])[0]; m[sel] = zs[sel]
        return w, m

    def grid(self, n=4001, nb=60):
        zs = [np.linspace(self.lo, self.hi, n)]
        for b in self.bnd:
            x = b['x']; zs += [x - np.geomspace(1e-10, 2e-2, nb), x + np.geomspace(1e-10, 2e-2, nb), [x]]
        for kind, x0, x1, dat in self.segs:
            if kind == 'pool': zs.append(np.linspace(x0, x1, 201))
        zs = np.unique(np.concatenate(zs)); zs = zs[(zs >= self.lo) & (zs <= self.hi)]
        # a boundary type belongs to the piece on its right (it is indifferent)
        w, m = self.wm(zs)
        for b in self.bnd:
            i = np.argmin(abs(zs - b['x'])); w[i], m[i] = b['right']
        U = self.U_at(zs, w, m)
        return zs, w, m, U

    def gaps(self):
        out = []
        for b in self.bnd:
            rl = b['left'][0] + self.C*b['left'][1]; rr = b['right'][0] + self.C*b['right'][1]
            if rr > rl + 1e-13: out.append((rl, rr, b['x']))
        return out

def ic_violation(P, zs, U, w, m):
    B, C, a = P.B, P.C, P.a
    r = w + C*m
    offers = np.unique(np.c_[r, m], axis=0)
    worst = -np.inf
    for i0 in range(0, len(zs), 1000):
        zz = zs[i0:i0+1000, None]
        L = (B*offers[None, :, 1] - offers[None, :, 0])**2 + a*(zz + C*offers[None, :, 1] - offers[None, :, 0])**2
        worst = max(worst, (U[i0:i0+1000] - L.min(1)).max())
    return worst

def off_rates(P, r_onpath, k=40, nout=20):
    g = np.r_[np.geomspace(1e-8, 0.5, k), 1 - np.geomspace(1e-8, 0.5, k)]
    out = []
    for rl, rr, _ in P.gaps(): out.append(rl + (rr - rl)*g)
    rmax, rmin = r_onpath.max(), r_onpath.min()
    out.append(rmax + np.geomspace(1e-8, 2, nout)); out.append(rmin - np.geomspace(1e-8, 2, nout))
    return np.concatenate(out)

def d1_fails(P, zs, U, rates, both=True):
    f = []
    for x in rates:
        e = d1_rate(P.B, P.C, P.a, zs, U, x, P.lo, P.hi)
        bad = not e['deterred']
        if both and not bad: bad = not d1_ok(P.B, P.C, P.a, zs, U, x, P.lo, P.hi)[0]
        if bad: f.append(x)
    return f
