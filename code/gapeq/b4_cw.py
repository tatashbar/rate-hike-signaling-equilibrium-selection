import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))  # own folder on sys.path (needed under python3 -I)
"""b4_cw: the window constant C_W of BOUND4.md Lemma W (certified, mpmath.iv).

Scaled units of RESULT.md: e = sum of 4 U[-1/5,1/5] on [-4/5,4/5], nu ~ U[-1/5,1/5], z = e + nu in [-1,1],
s = 4/5.  For F in W^{2,infty} on the window we bound

    sup_m | d^2/dm^2 E[F(e) | z = m] |  <=  C_W ||F''||_infty .

Edge regime 3/5 <= |m| <= 1: y = 4/5 - e has density 4 y^3 / L^4 on [0, L], L = 1 - |m|, so
    E = int_0^1 F(4/5 - L t) 4 t^3 dt,   d^2E/dm^2 = int_0^1 F''(4/5 - L t) 4 t^5 dt,   |.| <= (2/3) ||F''||.
Interior |m| <= 3/5: the window [a,b] = [m - 1/5, m + 1/5] lies in the support of e, E = N/Z with
N = int_a^b G f_e, Z = int_a^b f_e, G = F - l (l linear with slope the midpoint of F' on the window), and
    E'' = [G'_b f_b - G'_a f_a + (G_b - E) f'_b - (G_a - E) f'_a - 2 E' (f_b - f_a)] / Z,
with |G'| <= w/2, |G_b - E| <= (w/2)(b - s m), |G_a - E| <= (w/2)(s m - a), |E'| <= s w/2 (RESULT Lemma 2(c)),
w = osc_[a,b] F' <= (2/5) ||F''||.  Hence |E''| <= C(m) ||F''|| with
    C(m) = (1/5) [ f_a + f_b + (b - s m)|f'_b| + (s m - a)|f'_a| + 2 s |f_b - f_a| ] / Z .
We enclose sup_{0 <= m <= 3/5} C(m) on cells (m < 0 by reflection) in outward-rounded interval arithmetic.
Writes b4_cw.out (last line: C_W <= value).
"""
import os, sys, time
import mpmath as mp
from mpmath import iv
from math import comb
HERE = os.path.dirname(os.path.abspath(__file__))
iv.dps = 30
OUT = os.path.join(HERE, 'b4_cw.out')
LOG = []
def pr(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); LOG.append(s)

def pos(T, j):
    """interval (T - j)_+"""
    if T.b <= j:
        return iv.mpf(0)
    if T.a >= j:
        return T - j
    return iv.mpf([0, T.b - j])

def ih(T, k):
    """Irwin-Hall(4) on [0,4]: k=0 density, k=1 derivative, k=-1 CDF (interval T)."""
    pw, c = {0: (3, iv.mpf(1) / 6), 1: (2, iv.mpf(1) / 2), -1: (4, iv.mpf(1) / 24)}[k]
    s = iv.mpf(0)
    for j in range(5):
        if T.b > j:
            s += (-1) ** j * comb(4, j) * pos(T, j) ** pw
    return c * s

FIVE2 = iv.mpf(5) / 2           # e = (2/5) U - 4/5, U ~ IH(4):  t = (5/2)(x + 4/5)
def fe(X):  return FIVE2 * ih(FIVE2 * (X + iv.mpf(4) / 5), 0)
def fe1(X): return FIVE2 * FIVE2 * ih(FIVE2 * (X + iv.mpf(4) / 5), 1)
def Fe(X):  return ih(FIVE2 * (X + iv.mpf(4) / 5), -1)
def absb(X): return max(abs(X.a), abs(X.b))

t0 = time.time()
S = iv.mpf(4) / 5; NUH = iv.mpf(1) / 5
NC = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
pr('b4_cw: window constant C_W (Lemma W), scaled units, %d interior cells on m in [0, 3/5]' % NC)
best = mp.mpf(0); arg = None; rows = []
for i in range(NC):
    m0 = mp.mpf(3) / 5 * i / NC; m1 = mp.mpf(3) / 5 * (i + 1) / NC
    M = iv.mpf([m0, m1])
    a = M - NUH; b = M + NUH
    fa, fb = fe(a), fe(b); f1a, f1b = fe1(a), fe1(b)
    # Z >= F_e(b_lo) - F_e(a_hi)   (F_e increasing)
    Zlo = Fe(iv.mpf(b.a)).a - Fe(iv.mpf(a.b)).b
    assert Zlo > 0
    bms = b - S * M; ams = S * M - a
    num = absb(fa) + absb(fb) + absb(bms) * absb(f1b) + absb(ams) * absb(f1a) + 2 * S.b * absb(fb - fa)
    C = (iv.mpf(num) / 5 / iv.mpf(Zlo)).b
    if C > best:
        best = C; arg = (m0, m1)
    if i % (NC // 12) == 0 or i == NC - 1:
        rows.append((float(m0), float(m1), float(C)))
for r in rows:
    pr('  m in [%.4f, %.4f]: C(m) <= %.6f' % r)
import math
best_f = math.nextafter(float(mp.mpf(best.a if hasattr(best, 'a') else best)), math.inf)
CW = max(best_f, math.nextafter(2.0 / 3.0, math.inf))
pr('  sup interior C(m) <= %.12g (cell [%.4f, %.4f]); edge regime 2/3' % (best_f, float(arg[0]), float(arg[1])))
# float cross-check of the second-derivative formula against finite differences, for F(x) = sin(7x), cos(3x+1)
import numpy as np
from scipy.integrate import quad
def fe_f(x):
    t = 2.5 * (x + 0.8)
    return 2.5 * sum((-1) ** j * comb(4, j) * max(t - j, 0) ** 3 for j in range(5)) / 6
def Ecm(F, m):
    lo, hi = max(-0.8, m - 0.2), min(0.8, m + 0.2)
    num = quad(lambda x: F(x) * fe_f(x), lo, hi, epsabs=1e-14, epsrel=1e-13, limit=200)[0]
    den = quad(fe_f, lo, hi, epsabs=1e-14, epsrel=1e-13, limit=200)[0]
    return num / den
worst = 0.0
for F, F2n in ((lambda x: np.sin(7 * x), 49.0), (lambda x: np.cos(3 * x + 1), 9.0), (lambda x: x ** 2, 2.0)):
    for m in np.linspace(-0.98, 0.98, 50):
        h = 1e-3
        d2 = (Ecm(F, m + h) - 2 * Ecm(F, m) + Ecm(F, m - h)) / h ** 2
        worst = max(worst, abs(d2) / F2n)
pr('  [Numerical] max |FD d2/dm2 E[F|m]| / ||F\'\'|| over 3 test F, 50 m: %.4f  (<= C_W required)' % worst)
assert worst <= CW
pr('  total %.1fs' % (time.time() - t0))
pr('C_W <= %.12g' % CW)
open(OUT, 'w').write('\n'.join(LOG) + '\n')
