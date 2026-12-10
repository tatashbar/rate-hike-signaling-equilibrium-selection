# Shared numerics for G(B,C,a):  L(r,m,z) = (Bm - r)^2 + a (z + Cm - r)^2.
import numpy as np
from scipy.integrate import solve_ivp


class Game:
    def __init__(self, B, C, a):
        self.B, self.C, self.a = B, C, a
        self.D = D = B - C
        self.cFI = (B + a*(1 + C))/(1 + a)
        self.alpha = B*B + a*C*(1 + C)
        self.kd = (B + a*C)/self.alpha          # pole of Phi: r'(z) = 0
        self.k0 = 1/self.cFI                    # full-information (Riley) ray
        self.kB = 1/B                           # zero-inflation ray
        self.kQ = 1/(1 + C)                     # zero target-gap ray
        disc = a*(a + 4*D*(1 - D))
        self.real = disc >= 0
        if self.real:
            s = np.sqrt(disc)
            self.u_m = ((2*D + a) - s)/(2*(1 + a)); self.u_p = ((2*D + a) + s)/(2*(1 + a))
            self.c_m = C + self.u_m; self.c_p = C + self.u_p
            self.k_p = 1/self.c_p; self.k_m = 1/self.c_m

    # loss and pieces
    def L(self, r, m, z):
        return (self.B*m - r)**2 + self.a*(z + self.C*m - r)**2

    def Fstar(self, z):
        return self.a*(1 - self.D)**2*z**2/(1 + self.a)

    def Phi(self, k):
        return (1 + self.a)*(self.cFI*k - 1)/(self.alpha*k - (self.B + self.a*self.C))

    def dkdt(self, k):
        return self.Phi(k) - k

    def field(self, s, x):
        r, m = x
        return [self.alpha*m - (self.B + self.a*self.C)*r, (1 + self.a)*(self.cFI*m - r)]

    def rprime(self, r, m):
        """r'(z) on a separating branch through (r, m=z) (local IC)."""
        P = self.B*m - r; Q = (1 + self.C)*m - r
        return (self.B*P + self.a*self.C*Q)/(P + self.a*Q)

    def orbit(self, x0, s_end, events=None, max_step=np.inf, rtol=1e-11, atol=1e-13):
        return solve_ivp(self.field, (0, s_end), x0, events=events, rtol=rtol, atol=atol,
                         max_step=max_step, dense_output=True)


def d1_test(g, zs, U, rp, lo, hi, tol=1e-11):
    """Exact Cho-Kreps D1 test at an off-path rate rp for the stage game g.
    zs: type grid; U: equilibrium losses on the grid.  Beliefs are means m in [lo,hi].
    Gain of z at belief m: g_z(m) = U(z) - L(rp,m,z), a concave quadratic in m, so the strict gain set is an
    open interval (cen-rho, cen+rho).  z is deleted iff its weak gain set (intersected with I) is empty or is
    contained in the strict gain set of some other type.  Returns dict with
      anygain: some type strictly gains under some belief,
      surv: (min, max, count) of surviving types,
      deterred: there is a mean in [min surv, max surv] under which no type strictly gains,
      best: (m, max_z gain) at the most deterring mean in the survivors' hull."""
    B, C, a, D = g.B, g.C, g.a, g.D
    k2 = B*B + a*C*C
    cen = ((B + a*C)*rp - a*C*zs)/k2
    gam = U - a*(D*rp - B*zs)**2/k2
    rho = np.sqrt(np.maximum(gam, 0)/k2)
    Lw, Rw = cen - rho, cen + rho
    A = np.maximum(lo, Lw); Bz = np.minimum(hi, Rw)
    nonempty = (gam > tol) & (A <= Bz)
    if not nonempty.any():
        return dict(anygain=False, deterred=True, surv=None, best=None)
    idx = np.where(nonempty)[0]
    order = idx[np.argsort(Lw[idx])]
    Ls = Lw[order]; pm = np.maximum.accumulate(Rw[order])
    surv = []
    for i in idx:
        j = np.searchsorted(Ls, A[i] - tol, side='left')   # candidates z' with Lw' < A_i - tol
        if j == 0 or pm[j - 1] <= Bz[i] + tol:
            surv.append(i)
    surv = np.array(surv, dtype=int)
    if len(surv) == 0:
        zlo, zhi = lo, hi
    else:
        zlo, zhi = zs[surv].min(), zs[surv].max()
    mgrid = np.linspace(zlo, zhi, 401) if zhi > zlo else np.array([zlo])
    worst = np.array([np.max(U - g.L(rp, mm, zs)) for mm in mgrid])
    j = np.argmin(worst)
    return dict(anygain=True, deterred=worst[j] <= tol, surv=(zlo, zhi, len(surv)), best=(mgrid[j], worst[j]))


def onpath_ic(g, zs, r, m, chunk=2000):
    """Max over types of [U(z) - min over on-path pairs L(r_y, m_y, z)] >= 0; returns the max violation
    (positive = some type strictly prefers another on-path pair) and U."""
    U = g.L(r, m, zs)
    best = np.full_like(zs, np.inf)
    for i in range(0, len(zs), chunk):
        zz = zs[i:i + chunk][:, None]
        best[i:i + chunk] = np.min(g.L(r[None, :], m[None, :], zz), axis=1)
    return np.max(U - best), U


def offpath_d1(g, zs, U, rates, lo, hi):
    """Run d1_test at each off-path rate; return the list of failures (rate, info)."""
    fails = []
    for rp in rates:
        res = d1_test(g, zs, U, rp, lo, hi)
        if not res['deterred']:
            fails.append((rp, res))
    return fails
