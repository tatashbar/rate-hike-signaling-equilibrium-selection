"""f9_psi <f> [r_guess]: DESIGN step (no bound depends on it): choose the slope psi_hat(f) of the linear reference
Pi_L = psi_hat p (an exact rational, free in BOUND2) so that the prior-local ball radii
    delta_loc(p) = sup_{|y| <= p + 4/5 (paper)} |Pihat'(y) - psi_hat| + r      (F95.md, Lemma LOC)
are small where the anchored engine's TV2 is large (anchor value A0 -> 0, the switch side).
Objective (float, from engine profiles at a few A0): max over A0 of
    (1-q) rho kappa |c| a^2 delta_loc TV2(1, b/a) + (1-q) [beta rho + rho kappa (beta/kappa)] delta_loc TV1(a, b),
the delta-dependent part of the anchored row.  psi_hat is scanned over 81 values in [min Pihat', max Pihat'] and
rounded to a rational with denominator <= 1e9.  Writes f9_psi_<f>.json and f9_psi_<f>.out.
"""
import os, sys, json, time, math
import warnings; warnings.filterwarnings('ignore')
from fractions import Fraction as Fr
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import f9_common as F
f = sys.argv[1]; rg = float(sys.argv[2]) if len(sys.argv) > 2 else 2e-6
NH9 = F.get_nh(f)
LOG = []
def pr(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); LOG.append(s)
t0 = time.time()
M = F.model(f)
F.register(f, M.psi)                      # profiles at the midpoint slope (TV barely depends on psi_hat)
from l4_b2_core import BETA, KAPPA, RHO, S_, PBAR
from l4_b3_core import Ball, Envelope, anchored_cell
q = float(M.q); a = float(BETA / KAPPA * PBAR); b = float(BETA / KAPPA * S_ * RHO)
B = Ball(f, Fr(1, 10 ** 7)); C = B.CL; SC = 19.70451767 / float(C.gam.hi)
E = Envelope(B, SC)
cL = float(1 - C.Dfr); k = float(C.kfr)
A0max = cL * (k * 0.8 - 1)
grid = [1e-12] + list(10 ** __import__('numpy').linspace(-6, math.log10(A0max), 16))
prof = []
for A0 in grid:
    B.a, B.b = a, b; rs = anchored_cell(B, E, A0, A0 * 1.3, SC=SC)
    B.a, B.b = 1.0, b / a; rm = anchored_cell(B, E, A0, A0 * 1.3, SC=SC)
    prof.append((A0, rs['TV1'], rm['TV2']))
pr('f=%s: engine profiles at %d anchor values (A0max = %.4g)' % (f, len(grid), A0max))
for A0, t1, t2 in prof:
    pr('   A0 %.3e  TV1(a,b) %.5g  TV2(1,b/a) %.5g' % (A0, t1, t2))
psis = [M.slope_min + (M.slope_max - M.slope_min) * Fr(i, 80) for i in range(81)]
cabs = float(BETA / KAPPA) * float(M.psi)
coefA = (1 - q) * float(RHO) * float(KAPPA) * cabs * a * a
coefB = (1 - q) * (float(BETA) * float(RHO) + float(RHO) * float(BETA))
best = None
for ps in psis:
    obj = 0.0
    for A0, t1, t2 in prof:
        ph = min((1 + (A0 * 1.3 + a * 2e-4) / cL) / k, 0.8)
        Y = min(Fr(ph + 0.8).limit_denominator(10 ** 6) + Fr(1, 10 ** 6), Fr(8, 5))
        dl = float(F.E0(M, ps, Y)) + rg
        obj = max(obj, coefA * dl * t2 + coefB * dl * t1)
    if best is None or obj < best[0]:
        best = (obj, ps)
psi = Fr(best[1]).limit_denominator(10 ** 9)
pr('chosen psi_hat = %s = %.13f (objective %.4g; midpoint %.13f gives %s); global E0 = %.4e' % (
    psi, float(psi), best[0], float(M.psi), 'see scan', float(F.E0(M, psi, Fr(8, 5)))))
json.dump(dict(f=f, psi=str(psi), objective=best[0], r_guess=rg, Nh=NH9), open(F.PSIJ(f), 'w'), indent=1)
pr('total %.0fs' % (time.time() - t0))
open(os.path.join(HERE, 'f9_psi_%s.out' % f), 'w').write('\n'.join(LOG) + '\n')
