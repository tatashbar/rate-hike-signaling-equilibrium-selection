"""Profiles with finitely many pools and jumps for G(B,C,a), built outward from an anchor.

L(r,m,z) = (Bm-r)^2 + a(z+Cm-r)^2,  D = B-C,  w = r - C m,  P = Bm - r (scaled inflation).
Separating stretches solve the local-IC ODE  w' = D(Dz-w)/((Dz-w)+a(z-w))  (m = z);
the rays w = u_+- z are solutions.  At every boundary z_b between two pieces the boundary
type is indifferent between the pairs on its two sides (necessary for IC with sorting).
Pool beliefs are conditional means under the type density.

A profile spec is (anchor, right_steps, left_steps):
  anchor = ('ray', u, z1, z2) | ('pool', z1, z2, r_p)
  steps  = list of ('ode', z_next, k) or ('pool', z_next, k), applied outward; k picks the k-th
           indifference root counted from the boundary rate outward; the last step runs to the end.
Returns z grid, r, m on the grid, plus metadata, or None if the spec is infeasible
(no indifference root on the right side, ODE hits the singular line, rates not monotone).
"""
import numpy as np
from scipy.integrate import solve_ivp


class Density:
    def __init__(self, kind, lo, hi):
        self.kind, self.lo, self.hi = kind, lo, hi
    def mean(self, x, y):
        if self.kind == 'uniform':
            return 0.5 * (x + y)
        # triangular (2-|z|)/4 on [-2,2], restricted
        t = np.linspace(x, y, 2001); f = 2 - np.abs(t)
        return np.trapezoid(t * f, t) / np.trapezoid(f, t)


def roots_u(D, a):
    s = np.sqrt(a * (a + 4 * D * (1 - D)))
    return ((2 * D + a) - s) / (2 * (1 + a)), ((2 * D + a) + s) / (2 * (1 + a))


class Builder:
    def __init__(self, B, C, a, dens):
        self.B, self.C, self.a, self.dens = B, C, a, dens
        self.D = B - C
        self.um, self.up = roots_u(self.D, a)
        self.u0 = (self.D + a) / (1 + a)

    def L(self, r, m, z):
        return (self.B * m - r) ** 2 + self.a * (z + self.C * m - r) ** 2

    def sep_root(self, zb, U, side, r_other):
        """w at a separating start for type zb with loss U; side=+1 needs r > r_other."""
        D, a, u0 = self.D, self.a, self.u0
        Fmin = (D * zb - u0 * zb) ** 2 + a * (zb - u0 * zb) ** 2
        g = U - Fmin
        if g < 0:
            return []
        cands = [u0 * zb + s * np.sqrt(g / (1 + a)) for s in (1, -1)]
        cands = [w for w in cands if side * ((w + self.C * zb) - r_other) > 1e-12]
        return sorted(cands, key=lambda w: side * (w + self.C * zb))

    def pool_root(self, zb, U, mp, side, r_other):
        """r_p for a pool with belief mp entered at boundary type zb with loss U."""
        B, C, a = self.B, self.C, self.a
        # (Bm-r)^2 + a(zb+Cm-r)^2 = U ; quadratic in r: (1+a) r^2 - 2(Bm + a(zb+Cm)) r + ...
        A2 = 1 + a; A1 = -2 * (B * mp + a * (zb + C * mp)); A0 = (B * mp) ** 2 + a * (zb + C * mp) ** 2 - U
        disc = A1 * A1 - 4 * A2 * A0
        if disc < 0:
            return []
        cands = [(-A1 + s * np.sqrt(disc)) / (2 * A2) for s in (1, -1)]
        cands = [r for r in cands if side * (r - r_other) > 1e-12]
        return sorted(cands, key=lambda r: side * r)

    def ode(self, z0, w0, z1):
        D, a = self.D, self.a
        f = lambda t, y: [D * (D * t - y[0]) / ((D * t - y[0]) + a * (t - y[0]))]
        def sing(t, y): return (D * t - y[0]) + a * (t - y[0])
        sing.terminal = True
        sol = solve_ivp(f, [z0, z1], [w0], events=sing, dense_output=True, rtol=1e-10, atol=1e-12)
        if sol.status != 0:
            return None
        return sol.sol

    def build(self, spec, n=801):
        anchor, rsteps, lsteps = spec
        lo, hi = self.dens.lo, self.dens.hi
        pieces = []   # (z_from, z_to, kind, data)
        if anchor[0] == 'ray':
            _, u, z1, z2 = anchor
            pieces.append((z1, z2, 'fun', lambda z, u=u: u * z))
            right = (z2, u * z2 + self.C * z2, z2)      # boundary type, its r, its m
            left = (z1, u * z1 + self.C * z1, z1)
        else:
            _, z1, z2, rp = anchor
            mp = self.dens.mean(z1, z2)
            pieces.append((z1, z2, 'pool', (rp, mp)))
            right = (z2, rp, mp); left = (z1, rp, mp)
        for side, steps, start, end in ((1, rsteps, right, hi), (-1, lsteps, left, lo)):
            zb, rb, mb = start
            for k, (kind, znext, ch) in enumerate(steps):
                last = (k == len(steps) - 1)
                if last:
                    znext = end
                if side * (znext - zb) <= 0:
                    return None
                U = self.L(rb, mb, zb)
                if kind == 'ode':
                    cs = self.sep_root(zb, U, side, rb)
                    if ch >= len(cs):
                        return None
                    w0 = cs[ch]
                    sol = self.ode(zb, w0, znext)
                    if sol is None:
                        return None
                    a_, b_ = sorted((zb, znext))
                    pieces.append((a_, b_, 'fun', lambda z, s=sol: s(z)[0]))
                    wz = sol(znext)[0]
                    zb, rb, mb = znext, wz + self.C * znext, znext
                else:
                    a_, b_ = sorted((zb, znext))
                    mp = self.dens.mean(a_, b_)
                    cs = self.pool_root(zb, U, mp, side, rb)
                    if ch >= len(cs):
                        return None
                    rp = cs[ch]
                    pieces.append((a_, b_, 'pool', (rp, mp)))
                    zb, rb, mb = znext, rp, mp
            if steps == [] and side * (end - zb) > 0:
                return None   # anchor must be extended to the end by at least one step
        z = np.linspace(lo, hi, n)
        r = np.full(n, np.nan); m = np.full(n, np.nan); pid = np.full(n, -1)
        for i, (x, y, kind, data) in enumerate(pieces):
            sel = (z >= x - 1e-12) & (z <= y + 1e-12) & (pid < 0)
            if kind == 'pool':
                r[sel], m[sel] = data
            else:
                w = np.asarray(data(z[sel]), dtype=float)
                r[sel] = w + self.C * z[sel]; m[sel] = z[sel]
            pid[sel] = i
        if np.isnan(r).any():
            return None
        if np.any(np.diff(r) < -1e-10):
            return None
        return z, r, m, pieces


def backfire_stats(B, C, z, r, m, tol=1e-9):
    """Max rise of scaled inflation P = Bm - r between consecutive types whose rate rises."""
    P = B * m - r
    dr = np.diff(r); dP = np.diff(P)
    sel = dr > tol
    if not sel.any():
        return 0.0, 0.0
    rise = np.where(sel, dP, -np.inf)
    i = int(np.argmax(rise))
    return float(rise[i]), float(rise[i] / dr[i])
