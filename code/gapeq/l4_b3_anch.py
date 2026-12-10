"""l4_b3_anch <f> [rb]: b3_anch on l4_b3_core / l4_b2_core (rigorous elementary functions, CLOSE45.md S4).
Writes l4_b3_anch_<f>.out.

Original docstring: b3_anch <f> [rb]: certified anchored-stage constants of BOUND3.md (Proposition 4 and Theorem 5).

For every Pi in the slope-norm ball ||Pi - Pi_L||_X <= rb and every ANCHORED stage (prior p whose path starts at the
type edge with anchor value A0 = |Delta_p(edge)| > 0; A' = 1 - Dl >= c- > 0 so the path never meets Delta = 0), we
bound, uniformly,
    TV1 = sup ||DT[H]||_TV,   TV2 = sup ||D^2 T[H1, H2]||_TV     over |H| <= a, |H'| <= b,
by covering A0 in [A0min, A0max] with geometric cells and calling b3_core.anchored_cell on each (uniform over the
cell).  A0max = (1 - D-) d0max + (beta/kappa) Pbar rb  (d0max = k Pbar - 1, BOUND2).  The sliver (0, A0min) is
BOUND3 Lemma S5 (switch layer, anchored side): not certified here; we print the bounds at A0 = A0min, 10 A0min, ...
to show that they have saturated.

Then (BOUND3 Theorem 5, anchored stages)
    L_anch = (1 - q) beta rho [ (psi_L + rb) TV2 + 2 TV1 ]
is an upper bound of the anchored-stage part of the Lipschitz constant of Pi -> D(Pi) on the ball.
Writes b3_anch_<f>.out.
"""
import os, sys, time, math
import warnings
import numpy as np
import mpmath as mp
from fractions import Fraction as Fr
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
warnings.filterwarnings('ignore')          # cell-0 entries of vectorized arrays are overridden (analytic cell)
from l4_b3_core import Ball, Envelope, anchored_cell, u_
from l4_b2_core import from_fr, BETA, RHO, KAPPA, PBAR

f = sys.argv[1] if len(sys.argv) > 1 else '0.4'
rb = Fr(sys.argv[2]) if len(sys.argv) > 2 else (Fr(2, 100000) if f == '0.4' else Fr(16, 100000))
RAT = float(os.environ.get('B3_RATIO', '1.25' if f == '0.4' else '1.5'))
A0MIN = float(os.environ.get('B3_A0MIN', '1e-12'))
OUT = os.path.join(HERE, 'l4_b3_anch_%s.out' % f)
LOG = []
def pr(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); LOG.append(s)

t0 = time.time()
B = Ball(f, rb)
C = B.CL
gam = float(C.gam.hi)
SC = 1.0 if f == '0.4' else 19.70451767 / gam        # profile resolution scales with 1/gamma
E = Envelope(B, SC)
A0max = u_(float((from_fr(1 - B.Dmfr) * C.d0max).hi) + B.dDelta)
pr('b3_anch f=%s  rb=%s (=%.4g, slope norm)  D in [%.9f, %.9f]  c in [%.6g, %.6g]  a=%.4g b=%.4g'
   % (f, rb, float(rb), B.Dm, B.Dp, B.cm, B.cp, B.a, B.b))
pr('  anchored stages: A0 in (0, A0max], A0max = %.6g ; cells: geometric, ratio %.3g, from A0min = %.1e' % (A0max, RAT, A0MIN))
edges = [A0MIN]
while edges[-1] < A0max:
    edges.append(min(edges[-1] * RAT, A0max))
sup = dict(TV0=0.0, TV1=0.0, TV2=0.0)
arg = dict(TV0=None, TV1=None, TV2=None)
okall = True
rows = []
for i in range(len(edges) - 1):
    a0, a1 = edges[i], u_(edges[i + 1])
    r = anchored_cell(B, E, a0, a1, SC=SC)
    okall = okall and r['ok']
    for k in sup:
        if r[k] > sup[k]:
            sup[k] = r[k]; arg[k] = (a0, a1)
    rows.append((a0, a1, r['TV0'], r['TV1'], r['TV2'], r['ok'], r['n']))
pr('  %-24s %-10s %-11s %-11s %-4s %-6s' % ('A0 cell', 'TV0', 'TV1', 'TV2', 'ok', 'cells'))
step = max(1, len(rows) // 25)
for j, (a0, a1, T0, T1, T2, ok, n) in enumerate(rows):
    if j % step == 0 or j == len(rows) - 1:
        pr('  [%.3e, %.3e] %-10.5g %-11.6g %-11.6g %-4s %-6d' % (a0, a1, T0, T1, T2, ok, n))
pr('  all cells ok (x > 0 on every cell after the first, finite bounds): %s' % okall)
pr('  sup over [A0min, A0max]:  TV0 <= %.6g   TV1 <= %.6g (cell %s)   TV2 <= %.6g (cell %s)'
   % (sup['TV0'], sup['TV1'], '[%.2e,%.2e]' % arg['TV1'], sup['TV2'], '[%.2e,%.2e]' % arg['TV2']))
# saturation of the bounds as A0 -> 0 (evidence for Lemma S5; not a proof)
sat = []
for a0 in (A0MIN, 1e-16, 1e-20, 1e-24):
    r = anchored_cell(B, E, a0, a0 * 1.25, SC=SC)
    sat.append((a0, r['TV1'], r['TV2']))
pr('  saturation as A0 -> 0 [Numerical evidence for Lemma S5]: ' +
   '; '.join('A0=%.0e: TV1 %.6g TV2 %.6g' % s for s in sat))
# assembly, interval arithmetic
iv = mp.iv; iv.dps = 30
def X(fr):
    return iv.mpf(fr.numerator) / fr.denominator
one_q = 1 - X(C.q)
pref = one_q * X(BETA) * X(RHO)
psib = X(C.psi) + X(rb)
TV1 = iv.mpf(sup['TV1']); TV2 = iv.mpf(sup['TV2'])
Lan = pref * (psib * TV2 + 2 * TV1)
pr('  (1-q) beta rho = %s ; sup|Pi\'| on ball <= psi_L + rb = %s' % (mp.nstr(mp.mpf(pref.b), 8), mp.nstr(mp.mpf(psib.b), 8)))
pr('  L_anch = (1-q) beta rho [ (psi_L + rb) TV2 + 2 TV1 ] <= %s   [Certified, given Lemmas S1-S4 and the A0 sliver S5]'
   % mp.nstr(mp.mpf(Lan.b), 8))
thr = {'0.4': 63652.0, '0.95': 767.65}[f]
pr('  NK threshold (b3_nk): L < %g  ->  anchored stages %s (margin factor %.4g)'
   % (thr, 'PASS' if float(Lan.b) < thr else 'FAIL', thr / float(Lan.b)))
pr('  total %.0fs' % (time.time() - t0))
open(OUT, 'w').write('\n'.join(LOG) + '\n')
