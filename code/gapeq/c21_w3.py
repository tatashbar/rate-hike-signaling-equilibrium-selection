"""c21_w3: the third-derivative window constant of C21.md Lemma W3 (certified, mpmath.iv; polynomials only).

Scaled units: e = sum of 4 U[-1/5,1/5] on [-4/5,4/5], nu ~ U[-1/5,1/5], z = e + nu in [-1,1], s = 4/5.
For F in W^{3,infty} on [-4/5,4/5] let E(m) = E[F(e) | z = m].  Lemma W3 (C21.md section 2):

  edge regime 3/5 <= |m| <= 1:   E''(m) = int_0^1 F''(4/5 - L t) 4 t^5 dt   (L = 1 - |m|),
                                  so E'' is (4/7) ||F'''||-Lipschitz there;
  interior |m| <= 3/5:            E''' = [G''_b f_b - G''_a f_a + 2 G'_b f'_b - 2 G'_a f'_a + (G_b - E) f''_b
                                          - (G_a - E) f''_a - 3 E'' (f_b - f_a) - 3 E' (f'_b - f'_a)] / Z
                                  (G = F - l, l affine with slope the midpoint of F' on the window; E, E', E'' of G),
                                  so |E'''| <= C3(m) ||F''|| with
     C3(m) = [ f_a + f_b + (2/5)(|f'_a| + |f'_b|) + (1/5)((b - s m)|f''_b| + (s m - a)|f''_a|)
               + 3 C(m) |f_b - f_a| + (12/25) |f'_b - f'_a| ] / Z ,
     C(m)  = (1/5)[ f_a + f_b + (b - s m)|f'_b| + (s m - a)|f'_a| + 2 s |f_b - f_a| ] / Z     (Lemma W, b4_cw).
We enclose sup_{0 <= m <= 3/5} C3(m) (and C(m), as a cross-check of b4_cw.out) on cells, m < 0 by reflection.
A float finite-difference check of E''' on test functions is appended [Numerical].  Writes c21_w3.out; its last
two lines are 'C3_int <= value' and 'C_W <= value'.
"""
import os, sys, time, math
import mpmath as mp
from mpmath import iv
from math import comb
HERE = os.path.dirname(os.path.abspath(__file__))
iv.dps = 30
OUT = os.path.join(HERE, 'c21_w3.out')
LOG = []
def pr(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); LOG.append(s)

def pos(T, j):
    if T.b <= j:
        return iv.mpf(0)
    if T.a >= j:
        return T - j
    return iv.mpf([0, T.b - j])

def ih(T, k):
    """Irwin-Hall(4) on [0,4]: k=0 density, k=1, k=2 derivatives, k=-1 CDF (interval T)."""
    pw, c = {0: (3, iv.mpf(1) / 6), 1: (2, iv.mpf(1) / 2), 2: (1, iv.mpf(1)), -1: (4, iv.mpf(1) / 24)}[k]
    s = iv.mpf(0)
    for j in range(5):
        if T.b > j:
            s += (-1) ** j * comb(4, j) * pos(T, j) ** pw
    return c * s

FIVE2 = iv.mpf(5) / 2           # e = (2/5) U - 4/5, U ~ IH(4):  t = (5/2)(x + 4/5)
def fe(X):  return FIVE2 * ih(FIVE2 * (X + iv.mpf(4) / 5), 0)
def fe1(X): return FIVE2 ** 2 * ih(FIVE2 * (X + iv.mpf(4) / 5), 1)
def fe2(X): return FIVE2 ** 3 * ih(FIVE2 * (X + iv.mpf(4) / 5), 2)
def Fe(X):  return ih(FIVE2 * (X + iv.mpf(4) / 5), -1)
def absb(X): return max(abs(X.a), abs(X.b))

t0 = time.time()
S = iv.mpf(4) / 5; NUH = iv.mpf(1) / 5
NC = int(sys.argv[1]) if len(sys.argv) > 1 else 6000
pr('c21_w3: Lemma W3 window constants, scaled units, %d interior cells on m in [0, 3/5]' % NC)
bestC = mp.mpf(0); best3 = mp.mpf(0); arg3 = None; rows = []
for i in range(NC):
    m0 = mp.mpf(3) / 5 * i / NC; m1 = mp.mpf(3) / 5 * (i + 1) / NC
    M = iv.mpf([m0, m1])
    a = M - NUH; b = M + NUH
    fa, fb = fe(a), fe(b); f1a, f1b = fe1(a), fe1(b); f2a, f2b = fe2(a), fe2(b)
    Zlo = Fe(iv.mpf(b.a)).a - Fe(iv.mpf(a.b)).b       # Z >= F_e(b_lo) - F_e(a_hi) (F_e increasing)
    assert Zlo > 0
    Z = iv.mpf(Zlo)
    bms = b - S * M; ams = S * M - a
    numC = absb(fa) + absb(fb) + absb(bms) * absb(f1b) + absb(ams) * absb(f1a) + 2 * S.b * absb(fb - fa)
    Cm = iv.mpf((iv.mpf(numC) / 5 / Z).b)
    num3 = (absb(fa) + absb(fb) + iv.mpf(2) / 5 * (absb(f1a) + absb(f1b))
            + iv.mpf(1) / 5 * (absb(bms) * absb(f2b) + absb(ams) * absb(f2a))
            + 3 * Cm * absb(fb - fa) + iv.mpf(12) / 25 * absb(f1b - f1a))
    C3 = (iv.mpf(num3) / Z).b
    if Cm.b > bestC:
        bestC = Cm.b
    if C3 > best3:
        best3 = C3; arg3 = (m0, m1)
    if i % (NC // 12) == 0 or i == NC - 1:
        rows.append((float(m0), float(m1), float(Cm.b), float(C3)))
for r in rows:
    pr('  m in [%.4f, %.4f]: C(m) <= %.6f, C3(m) <= %.6f' % r)
C3f = math.nextafter(float(best3), math.inf)
CWf = max(math.nextafter(float(bestC), math.inf), math.nextafter(2.0 / 3.0, math.inf))
pr('  sup interior C3(m) <= %.12g (cell [%.4f, %.4f]); edge regime: E\'\' is (4/7)||F\'\'\'||-Lipschitz'
   % (C3f, float(arg3[0]), float(arg3[1])))
pr('  cross-check of Lemma W: sup interior C(m) <= %.12g on these cells (b4_cw.out, 3000 cells: 6.92736129795; C21.md uses the b4_cw value)' % CWf)

# ---------------------------------------------------------------- float finite-difference check [Numerical]
import numpy as np
from scipy.integrate import quad
def fe_f(x):
    t = 2.5 * (x + 0.8)
    return 2.5 * sum((-1) ** j * comb(4, j) * max(t - j, 0) ** 3 for j in range(5)) / 6
def Ecm(F, m):
    lo, hi = max(-0.8, m - 0.2), min(0.8, m + 0.2)
    num = quad(lambda x: F(x) * fe_f(x), lo, hi, epsabs=1e-15, epsrel=1e-14, limit=400)[0]
    den = quad(fe_f, lo, hi, epsabs=1e-15, epsrel=1e-14, limit=400)[0]
    return num / den
worst_i = 0.0; worst_e = 0.0
tests = ((lambda x: np.sin(7 * x), 49.0, 343.0), (lambda x: np.cos(3 * x + 1), 9.0, 27.0), (lambda x: x ** 3, 4.8, 6.0))
for F, F2n, F3n in tests:
    for m in np.linspace(-0.94, 0.94, 41):
        h = 2e-2
        d3 = (Ecm(F, m + 2 * h) - 2 * Ecm(F, m + h) + 2 * Ecm(F, m - h) - Ecm(F, m - 2 * h)) / (2 * h ** 3)
        if abs(m) <= 0.6 - 2 * h:
            worst_i = max(worst_i, abs(d3) / F2n)
        elif abs(m) >= 0.6 + 2 * h:
            worst_e = max(worst_e, abs(d3) / F3n)
pr('  [Numerical] max |FD d3/dm3 E[F|m]| / ||F\'\'||, |m| < 0.56: %.4f (<= C3_int) ; / ||F\'\'\'||, |m| > 0.64: %.4f (<= 4/7)'
   % (worst_i, worst_e))
assert worst_i <= C3f and worst_e <= 4.0 / 7.0 + 1e-3
pr('  total %.1fs' % (time.time() - t0))
pr('C3_int <= %.12g' % C3f)
pr('C_W <= %.12g' % CWf)
open(OUT, 'w').write('\n'.join(LOG) + '\n')
