"""c21_num: float cross-check [Numerical] of Lemma TZ3 (C21.md section 3) at f = 0.4.

Band and constants are those printed by c21_tz_0.4.out.  Fields Dl(m) = D- + (w/2)(1 + sin(k m + phase)) with
k = 2 L1 / w, so |Dl'| <= L1 and |Dl''| <= 2 L1^2 / w <= L2.  Through-zero paths by RK4 from m0 +- 1e-9 (as l_tz.py).
Checks: sup|lambda'| <= ell1 (on |m - m0| >= 1e-6), sup|lambda''| <= ell2 (on |m - m0| >= 1e-4; nearer, Phi/Delta is
float noise), with lambda'(m0) = Phi_D Dl'(m0)/(c + B) exactly at the TZ3(a) bound when Dl'(m0) = L1, and the third variation
  D^3[F1, F2, F2] = d^3/ds1 ds2^2 int lambda Delta f_z,  F1 = cos(3m+1) (A,B,C) = (1,3,9), F2 = 1 (1,0,0),
against D3(F1, F2, F2) of TZ3 (finite differences; noise level printed).  Writes c21_num.out.
"""
import os, sys, re, time, math
import numpy as np
from math import comb
from scipy.optimize import brentq
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'c21_num.out'); LOG = []
def pr(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); LOG.append(s)
T = open(os.path.join(HERE, 'c21_tz_0.4.out')).read()
gr = lambda pat: float(re.search(pat, T).group(1))
Dm = gr(r'Dl in \[([0-9.]+),'); Dp = gr(r'Dl in \[[0-9.]+, ([0-9.]+)\]')
L1 = gr(r"L1 = \|Dl'\| <= ([0-9.e-]+)"); L2 = gr(r"L2 = \|Dl''\| <= ([0-9.e-]+)")
ell1 = gr(r"ell1 = \|lambda'\| <= ([0-9.e-]+)"); ell2 = gr(r"ell2 = \|lambda''\| <= ([0-9.e-]+)")
w = Dp - Dm; kk = 2 * L1 / w
assert L1 * kk <= L2
def ih5(t): return sum((-1) ** j * comb(5, j) * max(t - j, 0.0) ** 4 for j in range(6)) / 24.0
def fz(m): return 2.5 * ih5(2.5 * (m + 1.0))
lamstar = lambda D: ((1 - 2 * D) + math.sqrt(1 + 4 * D - 4 * D * D)) / (4 * (1 - D))
def Phi(l, D):
    x = 2 * l - 1; return D * (1 - l) / x - l * (1 - D)
def grid_from(m0, side, edge):
    s = np.concatenate([np.geomspace(1e-9, 2e-3, 240), np.arange(2e-3 + 1e-4, abs(edge - m0), 1e-4), [abs(edge - m0)]])
    return m0 + side * s
def path(Dfun, Delta, grid):
    l = lamstar(Dfun(grid[0])); out = np.empty(len(grid)); out[0] = l
    f = lambda m, l: Phi(l, Dfun(m)) / Delta(m)
    for i in range(len(grid) - 1):
        m, h = grid[i], grid[i + 1] - grid[i]
        k1 = f(m, l); k2 = f(m + h / 2, l + h * k1 / 2); k3 = f(m + h / 2, l + h * k2 / 2); k4 = f(m + h, l + h * k3)
        l = l + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6; out[i + 1] = l
    return out
# TZ3 D3 for F1 = (1,3,9), F2 = F3 = (1,0,0), with the band and L1, L2 above (same formulas as c21_tz.py)
cm, cp = 1 - Dp, 1 - Dm
ll, lh = lamstar(Dm), lamstar(Dp); xlo, xhi = 2 * ll - 1, 2 * lh - 1
Blo = 1 + Dm * (1 / xhi ** 2 - 1); gp_ = Dm / (xhi ** 2 * cp); PhiD = ll + (1 - ll) / xlo
Pll = 4 * Dp / xlo ** 3; PlD = 1 / xlo ** 2 - 1
m_ = lambda E: (PhiD * E[1] + ell1 * E[0]) / Blo
mp_ = lambda E: ((Pll * ell1 + PlD * L1) * m_(E) + (PlD * ell1 + ell1) * E[1] + PhiD * E[2] + ell2 * E[0]) / (Blo + cm)
mij = lambda Ei, Ej: (Pll * m_(Ei) * m_(Ej) + PlD * (m_(Ei) * Ej[1] + m_(Ej) * Ei[1]) + Ei[0] * mp_(Ej) + Ej[0] * mp_(Ei)) / Blo
def D3(Ei, Ej, Ek):
    mi, mj, mk = m_(Ei), m_(Ej), m_(Ek); a_, b_, c_ = mij(Ei, Ej), mij(Ei, Ek), mij(Ej, Ek)
    ss = Dp / (xlo ** 2 * cm) * (a_ * Ek[0] + b_ * Ej[0] + c_ * Ei[0])
    sr = (4 / xlo ** 3 * (Ei[1] * mj * mk + Ej[1] * mi * mk + Ek[1] * mi * mj) + (Ei[1] * c_ + Ej[1] * b_ + Ek[1] * a_) / xlo ** 2
          + 24 * Dp / xlo ** 4 * mi * mj * mk + 4 * Dp / xlo ** 3 * (b_ * mj + c_ * mi + a_ * mk))
    return ss / gp_ + sr / (gp_ + 1)
D3b = D3((1, 3, 9), (1, 0, 0), (1, 0, 0))
t0 = time.time()
pr('c21_num [Numerical], f = 0.4 band [%.10f, %.10f]; L1 = %.4e, field |Dl\'\'| <= %.4e <= L2 = %.4e; ell1 = %.4e, ell2 = %.4e, D3 bound = %.4f'
   % (Dm, Dp, L1, L1 * kk, L2, ell1, ell2, D3b))
wl1 = wl2 = wd3 = 0.0
for phase, m0 in ((0.0, 0.0), (1.3, -0.6), (2.9, 0.45), (0.7, 0.85)):
    Dfun = lambda m, ph=phase: Dm + 0.5 * w * (1 + math.sin(kk * m + ph))
    def Delta(m, ph=phase, mz=m0):
        return (1 - Dm - 0.5 * w) * (m - mz) + 0.5 * w * (math.cos(kk * m + ph) - math.cos(kk * mz + ph)) / kk
    s1 = s2 = 0.0
    for side, edge in ((+1, 1.0), (-1, -1.0)):
        g_ = grid_from(m0, side, edge)
        if len(g_) < 300: continue
        l_ = path(Dfun, Delta, g_)
        lp = np.array([Phi(l, Dfun(m)) / Delta(m) for m, l in zip(g_[1:], l_[1:])])
        uu = np.abs(g_[1:] - m0); k1_ = uu >= 1e-6; k2_ = uu >= 1e-4      # float cancellation in Phi/Delta below
        lpp = np.gradient(lp, g_[1:])
        s1 = max(s1, float(np.max(np.abs(lp[k1_])))); s2 = max(s2, float(np.max(np.abs(lpp[k2_][2:-2]))))
    F = lambda m: math.cos(3 * m + 1); Fp = lambda m: -3 * math.sin(3 * m + 1)
    def value(a1, a2):
        D_ = lambda m: Dfun(m) - a1 * Fp(m)
        De = lambda m: Delta(m) + a1 * F(m) + a2
        mz = brentq(De, m0 - 0.3, m0 + 0.3, xtol=1e-15)
        tot = 0.0
        for side, edge in ((+1, 1.0), (-1, -1.0)):
            gg = grid_from(mz, side, edge)
            if abs(edge - mz) < 1e-6: continue
            lv = path(D_, De, gg)
            vv = lv * np.array([De(m) for m in gg]) * np.array([fz(m) for m in gg])
            tot += float(np.trapezoid(vv, gg)) * side
        return tot
    res = []
    for h in (2e-3, 1e-3):
        V = {(i, j): value(i * h, j * h) for i in (-1, 1) for j in (-1, 0, 1)}
        d3 = ((V[1, 1] - 2 * V[1, 0] + V[1, -1]) - (V[-1, 1] - 2 * V[-1, 0] + V[-1, -1])) / (2 * h ** 3)
        res.append(d3)
    wl1 = max(wl1, s1); wl2 = max(wl2, s2); wd3 = max(wd3, abs(res[-1]))
    pr('  phase %.1f m0 %+.2f: sup|lambda\'| %.3e, sup|lambda\'\'| %.3e, D^3[F1,1,1] fd(h=2e-3) %.4f fd(h=1e-3) %.4f'
       % (phase, m0, s1, s2, res[0], res[1]))
pr('  worst: sup|lambda\'| %.4e <= ell1 %.4e : %s' % (wl1, ell1, wl1 <= ell1))
pr('  worst: sup|lambda\'\'| %.4e <= ell2 %.4e : %s' % (wl2, ell2, wl2 <= ell2))
pr('  worst: |D^3[cos(3m+1),1,1]| %.4f <= D3 bound %.4f : %s' % (wd3, D3b, wd3 <= D3b))
pr('total %.1fs' % (time.time() - t0))
open(OUT, 'w').write('\n'.join(LOG) + '\n')
