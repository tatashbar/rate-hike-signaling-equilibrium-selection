"""l_tz: float cross-check [Numerical] of the through-zero lemmas TZ1-TZ2 as proved in LEMMAS.md.

Scaled units, f = 0.4 band of b4_x2_0.4.out: Dl in [D-, D+] = [0.9362489182, 0.9362805982], |Dl'| <= L_D = 0.0342904.
We take oscillating fields Dl(m) = Dm + (w/2)(1 + sin(k m + phase)) with k = 2 L_D / w (so |Dl'| = L_D at the
peaks), several zeros m0, and check:
  (b) sup |lambda'| <= ell1 = 0.0265676 ;
  (c) the kernel identity <T, F> = int F [ -b f + (-lambda'/x^2) E + Phi_D alpha E ]  (LEMMAS.md (TZ.6)) against a
      finite difference of int lambda Delta f_z in the direction Delta + eps F, and ||T||_TV <= T_tz = 1.1391864 ;
  (TZ2) |D^2 P[F1,F2]| / kappa <= V12 / kappa for F_i = cos-type directions, by a second finite difference.
Writes l_tz.out.
"""
import os, sys, time, math
import numpy as np
from math import comb
from scipy.integrate import cumulative_trapezoid
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'l_tz.out'); LOG = []
def pr(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); LOG.append(s)
Dm, Dp, LD = 0.9362489182, 0.9362805982, 0.0342904
ell1, Ttz = 0.0265676, 1.1391864
w = Dp - Dm; kk = 2 * LD / w
def ih5(t):
    return sum((-1) ** j * comb(5, j) * max(t - j, 0.0) ** 4 for j in range(6)) / 24.0
def fz(m):  # z = sum of 5 U[-1/5,1/5] on [-1,1]
    return 2.5 * ih5(2.5 * (m + 1.0))
lamstar = lambda D: ((1 - 2 * D) + math.sqrt(1 + 4 * D - 4 * D * D)) / (4 * (1 - D))
def Phi(l, D):
    x = 2 * l - 1; return D * (1 - l) / x - l * (1 - D)
def grid_from(m0, side, edge):
    s = np.concatenate([np.geomspace(1e-9, 2e-3, 240), np.arange(2e-3 + 1e-4, abs(edge - m0), 1e-4), [abs(edge - m0)]])
    return m0 + side * s
def path(Dfun, Delta, m0, side, grid):
    """bounded through-zero solution on one side of m0: classical RK4 from m0 + side*1e-9 with lambda*
    (errors from the start point decay like (1e-9/u)^g, g ~ 19.7)."""
    l = lamstar(Dfun(grid[0])); out = np.empty(len(grid)); out[0] = l
    f = lambda m, l: Phi(l, Dfun(m)) / Delta(m)
    for i in range(len(grid) - 1):
        m, h = grid[i], grid[i + 1] - grid[i]
        k1 = f(m, l); k2 = f(m + h / 2, l + h * k1 / 2); k3 = f(m + h / 2, l + h * k2 / 2); k4 = f(m + h, l + h * k3)
        l = l + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6; out[i + 1] = l
    return out
def run(phase, m0, F1=None, eps=1e-6):
    Dfun = lambda m: Dm + 0.5 * w * (1 + math.sin(kk * m + phase))
    # Delta(m) = int_{m0}^m (1 - Dl), closed form
    def Ffield(m): return 0.0
    def make(sig, F, Fp):
        D_ = lambda m: Dfun(m) - sig * Fp(m)
        Del = lambda m: ((1 - Dm - 0.5 * w) * (m - m0) + 0.5 * w * (math.cos(kk * m + phase) - math.cos(kk * m0 + phase)) / kk
                         + sig * F(m))
        return D_, Del
    return Dfun, make
t0 = time.time()
pr('l_tz [Numerical]: band [%.10f, %.10f], L_D = %.7f, ell1 = %.7f, T_tz = %.7f' % (Dm, Dp, LD, ell1, Ttz))
worst_lp = 0.0; worst_T = 0.0; worst_id = 0.0; worst_V = 0.0
for phase, m0 in ((0.0, 0.0), (1.3, -0.6), (2.9, 0.45)):
    if True:
        Dfun = lambda m, ph=phase: Dm + 0.5 * w * (1 + math.sin(kk * m + ph))
        def Delta(m, ph=phase, mz=m0):
            return (1 - Dm - 0.5 * w) * (m - mz) + 0.5 * w * (math.cos(kk * m + ph) - math.cos(kk * mz + ph)) / kk
        gR = grid_from(m0, +1, 1.0); gL = grid_from(m0, -1, -1.0)
        lR = path(Dfun, Delta, m0, +1, gR); lL = path(Dfun, Delta, m0, -1, gL)
        for g_, l_ in ((gR, lR), (gL, lL)):
            lp = np.array([Phi(l, Dfun(m)) / Delta(m) for m, l in zip(g_[1:], l_[1:])])
            worst_lp = max(worst_lp, float(np.max(np.abs(lp))))
        # kernel density on each side: E(t) = int_t^edge Q(t,m) f(m) dm, Q = exp(-int_t^m alpha), alpha = D/(x^2 Delta)
        TV = 0.0; dens_sides = []
        for g_, l_ in ((gR, lR), (gL, lL)):
            x = 2 * l_ - 1; Dv = np.array([Dfun(m) for m in g_]); Dl_ = np.array([Delta(m) for m in g_])
            al = Dv / (x ** 2 * np.abs(Dl_)); fv = np.array([fz(m) for m in g_])
            s = np.abs(g_ - g_[0])
            Aint = cumulative_trapezoid(al[1:], s[1:], initial=0.0); Aint = np.concatenate([[-np.inf], Aint])
            Aint[0] = -1e300
            # E(t_i) = sum_j>=i exp(-(A_j - A_i)) f_j ds  (backward recursion)
            E = np.zeros_like(s); ds = np.diff(s)
            for i in range(len(s) - 2, 0, -1):
                E[i] = math.exp(-(Aint[i + 1] - Aint[i])) * (E[i + 1] + 0.5 * fv[i + 1] * ds[i]) + 0.5 * fv[i] * ds[i]
            lpv = np.gradient(l_, s)
            b_ = (1 - l_) / x; PhD = l_ + b_
            dens = -b_ * fv - lpv / x ** 2 * E + PhD * al * E
            dens[0] = dens[1]
            TV += float(np.trapezoid(np.abs(dens[1:]), s[1:]))
            dens_sides.append((g_, dens, s))
        worst_T = max(worst_T, TV)
        # finite-difference check of <T,F> = d/dsig int lambda Delta f with F = cos(3 m + 1)
        F = lambda m: math.cos(3 * m + 1); Fp = lambda m: -3 * math.sin(3 * m + 1)
        def value(sig):
            D_ = lambda m: Dfun(m) - sig * Fp(m)
            De = lambda m: Delta(m) + sig * F(m)
            # new zero
            from scipy.optimize import brentq
            mz = brentq(De, m0 - 0.05, m0 + 0.05, xtol=1e-15)
            tot = 0.0
            for side, edge in ((+1, 1.0), (-1, -1.0)):
                gg = grid_from(mz, side, edge)
                ll = path(D_, De, mz, side, gg)
                vv = ll * np.array([De(m) for m in gg]) * np.array([fz(m) for m in gg])
                tot += float(np.trapezoid(vv[::-1], gg[::-1])) if side < 0 else float(np.trapezoid(vv, gg))
            return tot
        h = 1e-5
        fd = (value(h) - value(-h)) / (2 * h)
        an = 0.0
        for (g_, dens, s) in dens_sides:
            an += float(np.trapezoid(dens[1:] * np.array([F(m) for m in g_[1:]]), s[1:]))
        worst_id = max(worst_id, abs(fd - an))
        # second variation: F1 = F, F2 = 1 (constant) ; d2/ds1 ds2 int lambda Delta f
        F2 = lambda m: 1.0
        def value2(s1, s2):
            D_ = lambda m: Dfun(m) - s1 * Fp(m)
            De = lambda m: Delta(m) + s1 * F(m) + s2
            from scipy.optimize import brentq
            mz = brentq(De, m0 - 0.1, m0 + 0.1, xtol=1e-15)
            tot = 0.0
            for side, edge in ((+1, 1.0), (-1, -1.0)):
                gg = grid_from(mz, side, edge)
                ll = path(D_, De, mz, side, gg)
                vv = ll * np.array([De(m) for m in gg]) * np.array([fz(m) for m in gg])
                tot += float(np.trapezoid(vv[::-1], gg[::-1])) if side < 0 else float(np.trapezoid(vv, gg))
            return tot
        hh = 2e-4
        d2 = (value2(hh, hh) - value2(hh, -hh) - value2(-hh, hh) + value2(-hh, -hh)) / (4 * hh * hh)
        worst_V = max(worst_V, abs(d2))
        pr('  phase %.1f m0 %+.2f: sup|lambda\'| %.3e, ||T||_TV %.6f, <T,F> fd %.6f vs (TZ.6) %.6f, |D2[F,1]| %.4f'
           % (phase, m0, worst_lp, TV, fd, an, abs(d2)))
# V12(3+... ) envelope for F1 = cos(3m+1) (A=1, B=3) and F2 = 1 (A=1, B=0), per kappa
x_lo, Dpp = 0.8861838076, Dp
cm = 1 - Dp; cp = 1 - Dm
Blo = 1 + Dm * (1 / 0.8862346272 ** 2 - 1); g = Blo / cp; gpr = Dm / (0.8862346272 ** 2 * cp)
PhiDhi, = (1.007308938,)
mfun = lambda A, B: (PhiDhi * B + ell1 * A) / (cm * g)
m1, m2 = mfun(1, 3), mfun(1, 0)
sr = (m1 * 0 + m2 * 3) / x_lo ** 2 + 4 * Dpp * m1 * m2 / x_lo ** 3
ss = Dpp * (m1 * 1 + m2 * 1) / (x_lo ** 2 * cm)
V12k = 2 * sr / (gpr + 1) + ss / gpr
pr('  worst: sup|lambda\'| = %.4e <= ell1 = %.4e : %s' % (worst_lp, ell1, worst_lp <= ell1))
pr('  worst: ||T||_TV = %.6f <= T_tz = %.6f : %s' % (worst_T, Ttz, worst_T <= Ttz))
pr('  worst: |fd - (TZ.6)| = %.2e (finite-difference and quadrature error level)' % worst_id)
pr('  worst: |D^2[cos(3m+1), 1]| = %.4f <= V12/kappa(1,3;1,0) = %.4f : %s' % (worst_V, V12k, worst_V <= V12k))
pr('total %.1fs' % (time.time() - t0))
open(OUT, 'w').write('\n'.join(LOG) + '\n')
