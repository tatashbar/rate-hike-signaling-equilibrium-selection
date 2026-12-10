"""l4_b4_anch <f> [delta] [M]: b4_anch on l4_b3_core / l4_b2_core (rigorous elementary functions, CLOSE45.md S4).
Writes l4_b4_anch_<f>.out/.json.

Original docstring: b4_anch <f> [delta] [M]: certified anchored-stage constants for BOUND4.md (X2 bootstrap), via b3_core.

Reuses b3_core.anchored_cell (BOUND3 Proposition 4) unchanged.  For the slope-norm ball ||P - Pi_L||_X <= delta
(Ball(f, delta): Dl in D_L -+ (beta/kappa) rho s delta) and every anchored stage with anchor value
A0 in [A0min, A0max], we bound, uniformly,
    TV0 = ||T||_TV,  TV1(A,B) = sup ||DT[H]||_TV,  TV2(A,B) = sup ||D^2T[H1,H2]||_TV   over |H| <= A, |H'| <= B,
for the direction envelopes (A,B) that BOUND4 needs:
    std   : (a, b)                     a = (beta/kappa) Pbar, b = (beta/kappa) s rho  (unit X-directions)
    seg   : (2a, b)                    TV1 -> ||DT[H_delta]|| <= delta * TV1(2a, b)  (segment to the reference)
    mix   : (1, b/(2a))                TV2 -> ||D^2T[1, H_delta]|| <= 2 a delta * TV2(1, b/(2a))  (bilinearity)
    gt    : (eps_g, b M)               TV1 for the small part g~ of G_{P'}  (eps_g = (beta/kappa) delta)
    gp    : (|c| + eps_g, b M)         TV1 for G_{P'} itself (|c| = (beta/kappa) psi_hat), used for C21
The sliver A0 < A0min is BOUND3 Lemma S5 (not certified; saturation printed).  Writes b4_anch_<f>.out/.json.
"""
import os, sys, time, math, json
import warnings
import numpy as np
from fractions import Fraction as Fr
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
warnings.filterwarnings('ignore')
from l4_b3_core import Ball, Envelope, anchored_cell, u_
from l4_b2_core import from_fr, BETA, KAPPA, PBAR, S_, RHO

f = sys.argv[1] if len(sys.argv) > 1 else '0.4'
delta = Fr(sys.argv[2]) if len(sys.argv) > 2 else Fr(1, 250000)
Mfr = Fr(sys.argv[3]) if len(sys.argv) > 3 else Fr(1, 500)
RAT = float(os.environ.get('B4_RATIO', '1.25' if f == '0.4' else '1.5'))
A0MIN = 1e-12
OUT = os.path.join(HERE, 'l4_b4_anch_%s' % f)
LOG = []
def pr(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); LOG.append(s)

t0 = time.time()
B = Ball(f, delta)
C = B.CL
gam = float(C.gam.hi)
SC = 1.0 if f == '0.4' else 19.70451767 / gam
E = Envelope(B, SC)
a, b = B.a, B.b
eps_g = float(from_fr(BETA / KAPPA * delta).hi)
cabs = float(from_fr(BETA / KAPPA * C.psi).hi)
bM = float(from_fr(BETA / KAPPA * S_ * RHO * Mfr).hi)
ENV = dict(std=(a, b), seg=(u_(2 * a), b), mix=(1.0, u_(b / (2 * a) * (1 + 1e-15))),
           gt=(eps_g, bM), gp=(u_(cabs + eps_g), bM))
A0max = u_(float((from_fr(1 - B.Dmfr) * C.d0max).hi) + B.dDelta)
pr('b4_anch f=%s delta=%s (=%.4g) M=%s (=%.4g)  Dl in [%.10f, %.10f]  a=%.6g b=%.6g eps_g=%.6g |c|=%.8g'
   % (f, delta, float(delta), Mfr, float(Mfr), B.Dm, B.Dp, a, b, eps_g, cabs))
pr('  envelopes (A, B): ' + '; '.join('%s=(%.6g, %.6g)' % (k, v[0], v[1]) for k, v in ENV.items()))
pr('  anchored stages A0 in [%.0e, %.6g], geometric cells ratio %.3g' % (A0MIN, A0max, RAT))
edges = [A0MIN]
while edges[-1] < A0max:
    edges.append(min(edges[-1] * RAT, A0max))
sup = {k: dict(TV0=0.0, TV1=0.0, TV2=0.0) for k in ENV}
okall = True
for i in range(len(edges) - 1):
    a0, a1 = edges[i], u_(edges[i + 1])
    for k, (A, Bv) in ENV.items():
        B.a, B.b = A, Bv
        r = anchored_cell(B, E, a0, a1, SC=SC)
        okall = okall and r['ok']
        for q in ('TV0', 'TV1', 'TV2'):
            sup[k][q] = max(sup[k][q], r[q])
B.a, B.b = a, b
pr('  all cells ok: %s   (%d A0 cells, %.0fs)' % (okall, len(edges) - 1, time.time() - t0))
for k in ENV:
    pr('  %-4s (A,B)=(%.6g, %.6g):  TV0 <= %.8g  TV1 <= %.8g  TV2 <= %.8g' % ((k,) + ENV[k] + (sup[k]['TV0'], sup[k]['TV1'], sup[k]['TV2'])))
sat = []
for a0 in (A0MIN, 1e-18, 1e-24):
    vals = []
    for k in ('std', 'mix'):
        B.a, B.b = ENV[k]
        r = anchored_cell(B, E, a0, a0 * 1.25, SC=SC)
        vals.append((r['TV1'], r['TV2']))
    sat.append('A0=%.0e: std TV1 %.6g TV2 %.6g, mix TV2 %.6g' % (a0, vals[0][0], vals[0][1], vals[1][1]))
B.a, B.b = a, b
pr('  saturation as A0 -> 0 [Numerical, Lemma S5]: ' + '; '.join(sat))
pr('  total %.0fs' % (time.time() - t0))
json.dump(dict(f=f, delta=str(delta), M=str(Mfr), env=ENV, sup=sup, ok=okall, a=a, b=b, eps_g=eps_g, cabs=cabs,
               Dm=B.Dm, Dp=B.Dp, A0max=A0max), open(OUT + '.json', 'w'), indent=1)
open(OUT + '.out', 'w').write('\n'.join(LOG) + '\n')
