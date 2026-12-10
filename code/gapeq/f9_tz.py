"""f9_tz <f> <delta> <M>: the through-zero row of theta_B and of the K_M invariance test with the sharpened
constants of F95.md Lemma TZ1' (the same code as the through-zero block of f9_x2.py), on its own, for a ball
||P - Pi_L||_X <= delta about Pi_L = psi_hat p (psi_hat: f9_psi_<f>.json if present, else l4_b2_core.PSI) and
||P''|| <= M.  Purpose: show which half of the bootstrap fails at large f.  N_c (f-independent) and C_W are read
from l4_b2_cert_0.4.out and b4_cw.out.  Outward-rounded mpmath.iv.  Writes f9_tz_<f>_d<delta, / written o>.out.
"""
import os, sys, re
import mpmath as mp
from mpmath import iv
from fractions import Fraction as Fr
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
iv.dps = 40
f = sys.argv[1]; dfr = Fr(sys.argv[2]); Mfr = Fr(sys.argv[3])
OUT = os.path.join(HERE, 'f9_tz_%s_d%s.out' % (f, str(dfr).replace('/', 'o')))
LOG = []
def pr(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); LOG.append(s)
def X(q):
    q = Fr(q); return iv.mpf(q.numerator) / q.denominator
def up_str(s):
    m = re.match(r'^([0-9.]+)(e[-+]?\d+)?$', s.strip()); mant, ex = m.group(1), m.group(2) or 'e0'
    nd = len(mant.split('.')[1]) if '.' in mant else 0
    return iv.mpf(mant + ex) + iv.mpf('1e%d' % (int(ex[1:]) - nd))
def U(x): return mp.mpf(x.b)
def L(x): return mp.mpf(x.a)
def nf(x, d=6): return mp.nstr(U(x), d)
def Uiv(x): return iv.mpf(U(x))
import f9_common as F
import l4_b2_core as B2
if os.path.exists(F.PSIJ(f)):
    F.register(f)
from l4_b2_core import Calib, BETA, KAPPA, SIGMA, RHO, S_, PBAR
from l4_b3_core import Ball
C = Calib(f); psi = C.psi
q = X(C.q); oq = 1 - q; be = X(BETA); ka = X(KAPPA); rho = X(RHO); s_ = X(S_); sig = X(SIGMA)
bk = be / ka; a = bk * X(PBAR); b = bk * s_ * rho; cabs = bk * X(psi); M = X(Mfr); bM = b * M
Nc = up_str(re.search(r'N_c = sup_p .*?<= ([0-9.e-]+)', open(os.path.join(HERE, 'l4_b2_cert_0.4.out')).read()).group(1))
CW = up_str(re.search(r'C_W <= ([0-9.e-]+)', open(os.path.join(HERE, 'b4_cw.out')).read()).group(1))
minc = iv.mpf(re.search(r'inf_p int min\(A_c, B_c\) >= ([0-9.e-]+)', open(os.path.join(HERE, 'l4_b2_cert_0.4.out')).read()).group(1)) - iv.mpf('1e-8')
Nc2 = (1 + be + sig * ka) * rho ** 2 + be * rho ** 4 - 2 * rho ** 2 * iv.mpf(L(minc))
Bb = Ball(f, dfr)
Dm = X(Bb.Dmfr); Dp = X(Bb.Dpfr); cm = 1 - Dp; cp = 1 - Dm
def lamstar(D):
    return ((1 - 2 * D) + iv.sqrt(1 + 4 * D - 4 * D * D)) / (4 * (1 - D))
llo = iv.mpf(L(lamstar(Dm))); lhi = iv.mpf(U(lamstar(Dp)))
xlo = 2 * llo - 1; xhi = 2 * lhi - 1
Blo = 1 + Dm * (1 / xhi ** 2 - 1); Bhi = 1 + Dp * (1 / xlo ** 2 - 1)
g = Blo / cp; gp_ = Dm / (xhi ** 2 * cp)
PhiDhi = llo + (1 - llo) / xlo; bhi = (1 - llo) / xlo
Lam1 = Uiv(PhiDhi / Blo)
# the BOUND4 value: interval evaluation of the closed-form derivative of lambda* over the band
Dband = iv.mpf([L(Dm), U(Dp)])
sq = iv.sqrt(1 + 4 * Dband - 4 * Dband ** 2)
dl_old = (-2 + (2 - 4 * Dband) / sq) / (4 * (1 - Dband)) + ((1 - 2 * Dband) + sq) / (4 * (1 - Dband) ** 2)
def ellf(MM): return Bhi * Lam1 * (bk * rho ** 2 * CW * MM) / ((1 + g) * cm)
def mfun(A, Bv, ell): return (PhiDhi * Bv + ell * A) / Blo
def V12(A1, B1, A2, B2_, ell):
    m1 = mfun(A1, B1, ell); m2 = mfun(A2, B2_, ell)
    sr = (m1 * B2_ + m2 * B1) / xlo ** 2 + 4 * Dp * m1 * m2 / xlo ** 3
    ss = Dp * (m1 * A2 + m2 * A1) / (xlo ** 2 * cm)
    return ka * (sr / (gp_ + 1) + ss / gp_)
def Ttzf(ell): return bhi + PhiDhi + ell / (xlo ** 2 * (gp_ + 1))
ell1 = ellf(M); Ttz = Ttzf(ell1); eg = bk * X(dfr)
parts = (oq * be * rho * Ttz, oq * rho * cabs * V12(a, b, 1, 0, ell1), oq * rho * V12(a, b, eg, bM, ell1))
Ntz = q * Nc + sum(parts)
S2 = q * Nc2 * M + oq * rho ** 2 * (be * Ttz * M + cabs ** 2 * V12(1, 0, 1, 0, ell1) + 2 * cabs * V12(1, 0, eg, bM, ell1)
                                     + V12(eg, bM, eg, bM, ell1))
pr('f9_tz f=%s psi_hat=%s q=%s; ball delta=%s about Pi_L, M=%s (scaled units)' % (f, psi, C.q, dfr, Mfr))
pr('  Dl in [%s, %s]; lambda in [%s, %s]; c_- = %s' % (mp.nstr(L(Dm), 10), nf(Dp, 10), mp.nstr(L(llo), 10), nf(lhi, 10), nf(cm, 6)))
pr('  Lambda1: BOUND4 interval closed form %s ; TZ1\'(i) Phi_D,hi/B_lo = %s' % (nf(iv.mpf(max(abs(L(dl_old)), abs(U(dl_old))))), nf(Lam1, 8)))
pr('  B_lo = %s, g\' = %s, ell1 = %s, T_tz = %s' % (mp.nstr(L(Blo), 8), mp.nstr(L(gp_), 8), nf(ell1), nf(Ttz, 8)))
pr('  through-zero row: qN_c %s + (1-q)[%s, %s, %s] = %s  (< 1: %s)' % (nf(q * Nc), nf(parts[0]), nf(parts[1]), nf(parts[2]), nf(Ntz, 8), U(Ntz) < 1))
pr('  through-zero ||S(P)\'\'|| <= %s vs M = %s (ok: %s)' % (nf(S2), mp.nstr(L(M), 6), U(S2) <= L(M)))
open(OUT, 'w').write('\n'.join(LOG) + '\n')
