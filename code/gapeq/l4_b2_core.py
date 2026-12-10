"""l4_b2_core: b2_core with rigorous elementary functions (CLOSE45.md, S4).  Identical to b2_core.py except:
  * iexp, ilog, ilog1p, iexpm1 (hence ipow) are the outward enclosures of l4_rig (no libm call, no EPS_F margin);
  * fhat_float evaluates t**4 as (t*t)*(t*t) (no libm pow).
The remaining numpy transcendental calls (Calib.s_float, used only to choose the table nodes of Profile by
bisection) do not enter any bound: the table enclosures are recomputed rigorously at whatever nodes result.

Original docstring of b2_core: rigorous building blocks for BOUND2 (item 2 of CERT.md Section 4).

Everything is in scaled units (z in [-1,1], Pbar = 0.8); slopes and the operator
slope norm are the same as in paper units.

Contents
  * a light interval arithmetic on numpy arrays (outward rounding: one ulp
    for + - * /, a relative margin of 4e-15 (about 18 ulp) for exp/log/log1p,
    which covers numpy's libm error bound of a few ulp);
  * the calibration constants at the linear base Pi_L = psi_hat * p
    (D, R = lambda*(D), r2, gamma, Phi_D(R), k = (D-s)/(s(1-D)), ...),
    computed with mpmath interval arithmetic at 60 digits;
  * the universal anchored profile Lambda(s): closed form s(l) and a table
    l_0 = 1/2 < l_1 < ... < l_N with rigorous enclosures of s(l_k);
  * the exact type density fhat(y) = f_z(1-y) (n = 5) with an error margin.

No floating-point claim in BOUND2 depends on anything outside this file and
b2_cert.py, except the numpy/libm accuracy assumption stated above.
"""
import numpy as np
import mpmath as mp
from fractions import Fraction as Fr

mp.mp.dps = 60
mp.iv.dps = 60
EPS_F = 4e-15          # relative margin for exp / log / log1p results
TINY = 1e-300

# ----------------------------------------------------------------- intervals
def dn(x): return np.nextafter(x, -np.inf)
def up(x): return np.nextafter(x, np.inf)


class I:
    """Interval [lo, hi] on numpy arrays (or scalars)."""
    __slots__ = ('lo', 'hi')

    def __init__(self, lo, hi=None):
        self.lo = np.asarray(lo, float)
        self.hi = self.lo if hi is None else np.asarray(hi, float)

    @staticmethod
    def c(x):
        return x if isinstance(x, I) else I(x, x)

    def __add__(a, b):
        b = I.c(b); return I(dn(a.lo + b.lo), up(a.hi + b.hi))
    __radd__ = __add__

    def __neg__(a): return I(-a.hi, -a.lo)

    def __sub__(a, b):
        b = I.c(b); return I(dn(a.lo - b.hi), up(a.hi - b.lo))

    def __rsub__(a, b): return I.c(b) - a

    def __mul__(a, b):
        b = I.c(b)
        p = np.stack([a.lo * b.lo, a.lo * b.hi, a.hi * b.lo, a.hi * b.hi])
        return I(dn(p.min(0)), up(p.max(0)))
    __rmul__ = __mul__

    def inv(a):
        assert np.all((a.lo > 0) | (a.hi < 0)), 'division by an interval containing 0'
        return I(dn(1.0 / a.hi), up(1.0 / a.lo))

    def __truediv__(a, b): return a * I.c(b).inv()

    def __rtruediv__(a, b): return I.c(b) * a.inv()

    def __getitem__(a, k): return I(a.lo[k], a.hi[k])

    def __repr__(a): return 'I(%r, %r)' % (a.lo, a.hi)

    def mid(a): return 0.5 * (a.lo + a.hi)


import l4_rig as RIG


def iexp(a):
    a = I.c(a)
    return I(RIG.exp_lo(a.lo), RIG.exp_hi(a.hi))


def ilog(a):
    a = I.c(a); assert np.all(a.lo > 0)
    return I(RIG.log_lo(a.lo), RIG.log_hi(a.hi))


def ilog1p(a):
    a = I.c(a); assert np.all(a.lo > -1)
    return I(RIG.log1p_lo(a.lo), RIG.log1p_hi(a.hi))


def iexpm1(a):
    a = I.c(a)
    return I(RIG.expm1_lo(a.lo), RIG.expm1_hi(a.hi))


def isqrt(a):
    a = I.c(a); assert np.all(a.lo >= 0)
    return I(dn(np.sqrt(a.lo)), up(np.sqrt(a.hi)))


def ipow(a, e):
    """a ** e for a > 0 (e an interval or float)."""
    return iexp(ilog(a) * e)


def from_mp(x):
    """mpmath interval (or number) -> float interval, outward."""
    if isinstance(x, mp.ctx_iv.ivmpf):
        return I(dn(float(x.a)), up(float(x.b)))
    v = float(x); return I(dn(v), up(v))


def from_fr(q):
    v = float(q)
    return I(dn(v), up(v))


def gamma_n(n):
    """Higham's gamma_n = n u / (1 - n u), u = 2^-53."""
    u = float(np.ldexp(1.0, -53))     # exact
    return n * u / (1 - n * u)


def sum_up(x):
    """Upper bound of the exact sum of nonnegative floats x (float summation)."""
    x = np.asarray(x, float); assert np.all(x >= 0)
    s = float(np.sum(x)); return up(s * (1 + 2 * gamma_n(x.size + 1)))


def cumsum_bounds(x):
    """Prefix sums C[m] = sum_{k<m} x_k of nonnegative floats: returns (lo, hi)."""
    x = np.asarray(x, float); assert np.all(x >= 0)
    c = np.concatenate([[0.0], np.cumsum(x)])
    g = 2 * gamma_n(x.size + 1)
    return dn(c * (1 - g)), up(c * (1 + g))


def suffix_bounds(x):
    """Suffix sums T[m] = sum_{k>=m} x_k of nonnegative floats: returns (lo, hi)."""
    x = np.asarray(x, float); assert np.all(x >= 0)
    c = np.concatenate([np.cumsum(x[::-1])[::-1], [0.0]])
    g = 2 * gamma_n(x.size + 1)
    return dn(c * (1 - g)), up(c * (1 + g))


# ------------------------------------------------------------- calibration
S_ = Fr(4, 5); RHO = Fr(1, 2); BETA = Fr(99, 100); KAPPA = Fr(1, 10); SIGMA = Fr(1)
PBAR = Fr(4, 5)                                     # scaled units
PSI = {'0.4': Fr(29937281, 870009490), '0.95': Fr(44964815, 919364697)}
QN = {'0.4': Fr(72121410, 437827309), '0.95': Fr(120805681, 557894992)}
FZ0 = Fr(575, 384)                                 # f_z(0), n = 5, scaled units
LC = (1 + BETA + SIGMA * KAPPA) * RHO + BETA * RHO ** 2   # H1 Thm 3.4 constrained bound


class Calib:
    """Constants of the linear base Pi_L = psi_hat p at f (exact rationals + intervals)."""

    def __init__(self, f):
        self.f = f
        psi = PSI[f]; self.psi = psi; self.q = QN[f]
        D = S_ + BETA / KAPPA * psi * RHO * S_            # D_L, exact rational
        self.Dfr = D
        self.kfr = (D - S_) / (S_ * (1 - D))             # m0 = k p
        self.Kafr = D / (1 - D)
        iv = mp.iv
        Dm = iv.mpf(D.numerator) / D.denominator
        sq = iv.sqrt(1 + 4 * Dm - 4 * Dm * Dm)
        Rm = ((1 - 2 * Dm) + sq) / (4 * (1 - Dm))
        r2m = ((1 - 2 * Dm) - sq) / (4 * (1 - Dm))
        xRm = 2 * Rm - 1
        gam = 2 * (Rm - r2m) / xRm                       # gamma = -Phi_lambda(R)/(1-D)
        PhiDR = Rm + (1 - Rm) / xRm
        self.mp = dict(D=Dm, R=Rm, r2=r2m, xR=xRm, gam=gam, PhiDR=PhiDR)
        self.D = from_mp(Dm); self.R = from_mp(Rm); self.r2 = from_mp(r2m)
        self.xR = from_mp(xRm); self.halfR = from_mp(Rm - iv.mpf(1) / 2)   # R - 1/2
        self.half_r2 = from_mp(iv.mpf(1) / 2 - r2m)                       # 1/2 - r2
        self.Rr2 = from_mp(Rm - r2m)
        self.al1 = from_mp(xRm / (Rm - r2m)); self.al2 = from_mp((2 * r2m - 1) / (Rm - r2m))
        self.one_m2r2 = from_mp(1 - 2 * r2m)
        self.Ka = from_fr(self.Kafr)
        self.gam = from_mp(gam); self.gm1 = from_mp(gam - 1)   # = a(R) = Ka / xR^2
        self.gm2 = from_mp(gam - 2)
        self.PhiDR = from_mp(PhiDR); self.cR = from_mp(PhiDR - Rm)
        self.k = from_fr(self.kfr)
        self.d0max = from_fr(self.kfr * PBAR - 1)        # m0 - 1 at p = Pbar
        self.ps = from_fr(1 / self.kfr)                  # switch prior (scaled)
        assert self.d0max.lo > 0

    # --- closed-form profile functions of l (Lambda = l), as intervals
    def s_x(self, x):
        """s(l) for l = 1/2 + x/2, x a float array in (0, 1]."""
        xI = I(x)
        t1 = ilog1p(-(xI / self.xR)) * self.al1
        t2 = ilog1p(xI / self.one_m2r2) * self.al2
        return (t2 - t1) * 0.5

    def s_r(self, r):
        """s(l) for l = R - r, r a float array in (0, R - 1/2)."""
        rI = I(r)
        x = self.xR - rI * 2.0
        t1 = ilog((self.halfR) / rI) * self.al1
        t2 = ilog1p(x / self.one_m2r2) * self.al2
        return (t1 + t2) * 0.5

    def s_float(self, x=None, r=None):
        m = self.mp; R = float(m['R'].mid); r2 = float(m['r2'].mid)
        al1 = (2 * R - 1) / (R - r2); al2 = (2 * r2 - 1) / (R - r2)
        if x is not None:
            return 0.5 * (-al1 * np.log1p(-x / (2 * R - 1)) + al2 * np.log1p(x / (1 - 2 * r2)))
        xx = (2 * R - 1) - 2 * r
        return 0.5 * (al1 * np.log((R - 0.5) / r) + al2 * np.log1p(xx / (1 - 2 * r2)))


class Profile:
    """Table l_0 = 1/2 < l_1 < ... < l_N of the universal anchored profile.

    Cell k is the s-interval [s(l_k), s(l_{k+1})]; on it Lambda runs over
    [l_k, l_{k+1}] exactly.  s(l_k) is enclosed in [slo[k], shi[k]].
    """

    def __init__(self, C, s_end=4.5, h=1e-3, s_geo0=1e-12, ngeo=700, s_geo1=6e-3):
        self.C = C
        R = float(C.mp['R'].mid)
        s075 = float(C.s_float(x=np.array([0.5]))[0])
        targ = np.concatenate([np.geomspace(s_geo0, s_geo1, ngeo),
                               np.arange(s_geo1 + h, s_end + h / 2, h)])
        targ = targ[targ <= s_end + 1e-12]
        tx = targ[targ < s075]; tr = targ[targ >= s075]
        # vectorized bisection for the float parameters
        lo = np.full(tx.size, 1e-300); hi = np.full(tx.size, 0.5)
        for _ in range(200):
            m = 0.5 * (lo + hi); v = C.s_float(x=m)
            lo = np.where(v < tx, m, lo); hi = np.where(v < tx, hi, m)
        xs = hi
        lo = np.full(tr.size, 1e-300); hi = np.full(tr.size, R - 0.75)
        for _ in range(1200):
            m = np.where(hi / lo > 4, np.sqrt(lo * hi), 0.5 * (lo + hi))
            v = C.s_float(r=m)
            lo = np.where(v > tr, m, lo); hi = np.where(v > tr, hi, m)
        rs = hi
        # intervals at the table points (k >= 1)
        sx = C.s_x(xs); sr = C.s_r(rs)
        xI_a = I(xs); lI_a = xI_a * 0.5 + 0.5; rI_a = C.R - lI_a
        rI_b = I(rs); lI_b = C.R - rI_b; xI_b = C.xR - rI_b * 2.0
        cat = lambda a, b: I(np.concatenate([[0.0], a.lo, b.lo]), np.concatenate([[0.0], a.hi, b.hi]))
        self.s = cat(sx, sr)
        self.l = cat(lI_a, lI_b); self.l.lo[0] = self.l.hi[0] = 0.5
        self.x = cat(xI_a, xI_b)
        self.r = cat(rI_a, rI_b); self.r.lo[0] = C.halfR.lo; self.r.hi[0] = C.halfR.hi
        self.slo, self.shi = self.s.lo, self.s.hi
        assert np.all(self.slo[1:] > self.shi[:-1]), 'table enclosures overlap'
        assert np.all(self.x.lo[1:] > 0) and np.all(self.r.lo > 0)
        self.N = self.s.lo.size - 1      # cells 0..N-1
        # cell widths
        self.wup = up(self.shi[1:] - self.slo[:-1])
        self.wlo = np.maximum(dn(self.slo[1:] - self.shi[:-1]), 0.0)
        # pointwise functions at l_k, k >= 1 (index 0 left as nan: never used)
        x = self.x[1:]; l = self.l[1:]; r = self.r[1:]
        nanI = lambda a: I(np.concatenate([[np.nan], a.lo]), np.concatenate([[np.nan], a.hi]))
        self.a = nanI(C.Ka / (x * x))                         # a = D/((1-D) x^2), decreasing
        self.Lp = nanI(r * (l - C.r2) * 2.0 / x)              # Lambda' = 2(R-l)(l-r2)/x, decreasing
        self.b = nanI((1.0 - l) / x)                          # b = (1-l)/x, decreasing
        self.PhiD = nanI(l + (1.0 - l) / x)                   # Phi_D = l + b, decreasing
        # delta a = a - a(R) = Ka (xR^2 - x^2)/(x^2 xR^2), xR - x = 2 r
        self.da = nanI(C.Ka * (r * 2.0) * (C.xR + x) / (x * x * C.xR * C.xR))
        self.A1 = nanI((C.Ka * (r * 2.0) * (C.xR + x) / (x * x * C.xR * C.xR)) * (l + (1.0 - l) / x)
                       + r * (l - C.r2) * 2.0 / (x * x * x))  # Phi_D da + Lambda'/x^2, decreasing
        self.dL = up(self.l.hi[1:] - self.l.lo[:-1])         # int_cell Lambda' = l_{k+1} - l_k
        # first-cell constants (sigma in [0, s(l_1)])
        l1 = self.l[1]
        m1 = (C.R - l1) * (l1 - C.r2)                         # min_{[1/2,l1]} (R-u)(u-r2)
        self.m1 = m1
        self.c2 = m1 * 8.0                                    # x^2 >= c2 * sigma on cell 0
        self.Kb = C.halfR * (l1 - C.r2) * 2.0                 # Lambda' <= Kb / x on cell 0
        # int_0^{s1} Phi_D dsigma <= (l1-1/2)(2 l1^2 - 2 l1 + 1)/(2 m1)
        self.PhiW0 = (l1 - 0.5) * (l1 * l1 * 2.0 - l1 * 2.0 + 1.0) / (m1 * 2.0)
        # a(sigma) sigma <= Ka/(8 m1) on cell 0
        self.as0 = C.Ka / (m1 * 8.0)

    def report(self):
        return ('profile table: N = %d cells, s_end in [%.6f, %.6f], max cell width %.2e, '
                'l_N = %.15f, R - l_N in [%.3e, %.3e]'
                % (self.N, self.slo[-1], self.shi[-1], self.wup.max(), self.l.lo[-1],
                   self.r.lo[-1], self.r.hi[-1]))


# ------------------------------------------------------------- type density
_C5 = [1, 5, 10, 10, 5, 1]


def fhat_float(y):
    """fhat(y) = f_z(1 - y), y in [0, 2]; f_z = density of the mean of 5 U(-1,1)."""
    y = np.asarray(y, float)
    u = 2.5 * np.minimum(y, 2.0 - y)
    v = np.zeros_like(u)
    for k in range(3):
        t = np.maximum(u - k, 0.0)
        t2 = t * t
        v = v + ((-1) ** k) * _C5[k] * (t2 * t2)
    v = 5.0 / 48.0 * v
    return np.where((y >= 0) & (y <= 2), v, 0.0)


FH_ERR = 1e-11       # absolute error bound of fhat_float (terms <= 40, <= 15 roundings each)
FHMAX = float(FZ0) + FH_ERR


def fhat_up_on(zlo, zhi):
    """Upper bound of fhat on [zlo, zhi] (fhat is symmetric unimodal with peak at y=1)."""
    zlo = np.asarray(zlo, float); zhi = np.asarray(zhi, float)
    a = np.maximum(zlo, 0.0); b = np.minimum(zhi, 2.0)
    pt = np.clip(1.0, a, b)
    v = fhat_float(pt) + FH_ERR
    return np.where(a > 2.0, 0.0, v)


def fhat_lo_on(zlo, zhi):
    """Lower bound of fhat on [zlo, zhi] (0 if the interval leaves [0, 2])."""
    zlo = np.asarray(zlo, float); zhi = np.asarray(zhi, float)
    v = np.minimum(fhat_float(np.clip(zlo, 0, 2)), fhat_float(np.clip(zhi, 0, 2))) - FH_ERR
    return np.where((zlo < 0) | (zhi > 2.0), 0.0, np.maximum(v, 0.0))
