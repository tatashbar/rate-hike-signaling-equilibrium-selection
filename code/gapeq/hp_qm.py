"""hp_qm: the base point (q_M, Pi_M) for RESULT Thm 7 (H1PROPER.md section 7), calibration B = (0.8, 0.5, 1), n = 5.

Certified here:
  (a) D_M = 1 - rho (1 - s) = 9/10, psi_M = kappa (D_M/s - 1)/(beta rho) = 5/198, k = 5/4, k Pbar = 1 (switch prior = Pbar);
      R = lambda*(D_M); psi_u = beta rho R psi_M; psi_c = (1+beta+sigma kappa) rho psi_M - beta rho^2 psi_M + kappa;
      q_M = (psi_M - psi_u)/(psi_c - psi_u)  (= G0/(G0 - G1) of h_H2_bound, asserted).
  (b) exact defect: S_q(Pi_M) - Pi_M = (q - q_M)(psi_c - psi_u) p, so eta(q) = (q - q_M)(psi_c - psi_u), ||delta''|| = 0.
  (c) on B_M(r, M) = {||P - Pi_M||_X <= r, ||P''|| <= M}: the through-zero row and through-zero M-invariance term,
      with the TZ1'/TZ3 constants on the band Dl in [D_M - b r, D_M + b r] (same formulas as f9_x2 / c21_tz).
  (d) every anchored prior of every P in B_M has anchor value A0 in (0, a r]  (the sliver regime only).
Printed, not certified: the epsilon that the bootstrap would give IF the anchored rows on B_M were no larger than the
through-zero rows (the anchored engine has not been run on the D_M band; see H1PROPER.md section 7).
Writes hp_qm.out.  Run without python -I.
"""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import mpmath as mp
from mpmath import iv
from fractions import Fraction as Fr
import hp_common as H
from hp_common import X, U, L, nf, nl, imax, Band, TZ3, lamstar
LOG = []
def pr(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); LOG.append(s)
t0 = time.time()
c = H.load('0.4')                      # only the calibration constants, C_W, N_c, N_c2 (P- and q-free) are used
be, ka, rho, s_, sig, bk, a, b = c.be, c.ka, c.rho, c.s_, c.sig, c.bk, c.a, c.b
from l4_b2_core import BETA, KAPPA, SIGMA, RHO, S_, PBAR
DMf = 1 - RHO * (1 - S_); psiMf = KAPPA * (DMf / S_ - 1) / (BETA * RHO); kf = (DMf - S_) / (S_ * (1 - DMf))
assert DMf == Fr(9, 10) and psiMf == Fr(5, 198) and kf * PBAR == 1
DM = X(DMf); psiM = X(psiMf)
R = lamstar(DM)
psiu = be * rho * R * psiM
psic = c.A1c * rho * psiM - be * rho ** 2 * psiM + ka
qM = (psiM - psiu) / (psic - psiu)
G0 = psiM * (1 - be * rho * R); G1 = psiM * ((1 - rho) * (1 - be * rho) - sig * ka * rho) - ka
qM2 = G0 / (G0 - G1)
assert U(abs(qM - qM2)) < mp.mpf('1e-30')
dpsi = psic - psiu
pr('hp_qm: D_M = %s, psi_M = %s, k = %s (k Pbar = 1: switch prior at Pbar), R = lambda*(D_M) = %s' % (DMf, psiMf, kf, nf(R, 12)))
pr('[base] psi_c = %s, psi_u = beta rho R psi_M = %s, psi_c - psi_u = %s ; q_M = (psi_M - psi_u)/(psi_c - psi_u) = %s (= G0/(G0-G1))'
   % (nf(psic, 10), nf(psiu, 10), nf(dpsi, 10), mp.nstr(mp.mpf(qM.a), 12)))
pr('[defect] S_q(Pi_M) - Pi_M = (q - q_M)(psi_c - psi_u) p exactly: eta(q) = %s (q - q_M), ||delta\'\'|| = 0  [Proved]' % nf(dpsi, 10))


def rows(r, M):
    """through-zero row N_tzU and through-zero S2 term on B_M(r, M) (TZ1'/TZ3 constants, f9_x2 / c21_tz formulas)."""
    r = iv.mpf(r); M = iv.mpf(M)
    Bd = Band(DM - b * r, DM + b * r)
    T = TZ3(Bd, bk * rho ** 2 * c.CW * M, iv.mpf(0))
    cabs = bk * psiM; eg = bk * r; bM = b * M
    V = lambda Ei, Ej: ka * T.D2(Ei, Ej)
    Z = iv.mpf(0)
    NtzU = be * rho * T.Ttz + rho * (cabs * V((a, b, Z), (iv.mpf(1), Z, Z)) + V((a, b, Z), (eg, bM, Z)))
    S2U = rho ** 2 * (be * T.Ttz * M + cabs ** 2 * V((iv.mpf(1), Z, Z), (iv.mpf(1), Z, Z))
                      + 2 * cabs * V((iv.mpf(1), Z, Z), (eg, bM, Z)) + V((eg, bM, Z), (eg, bM, Z)))
    return NtzU, S2U, T, Bd


pr('[through-zero rows on B_M(r, M)]  theta_tz(q) = q N_c + (1-q) N_tzU ; N_c <= %s (P- and q-free, l4_b2_cert)' % nf(c.Nc, 8))
pr('  %-9s %-8s %-13s %-12s %-12s %-12s %-12s' % ('r', 'M', 'band x_lo', 'g', 'N_tzU', 'theta_tz(q_M)', 'S2_tz(q_M)'))
tab = []
for r in ('1e-7', '1e-6', '1e-5', '1e-4', '1e-3'):
    for M in ('1e-3', '1e-2'):
        N, S2, T, Bd = rows(r, M)
        th = qM * c.Nc + (1 - qM) * N
        s2 = qM * c.Nc2 * iv.mpf(M) + (1 - qM) * S2
        tab.append((r, M, N, th, s2))
        pr('  %-9s %-8s %-13s %-12s %-12s %-12s %-12s' % (r, M, nl(Bd.xlo, 8), nl(Bd.g, 6), nf(N, 8), nf(th, 8), nf(s2, 6)))
pr('  (H1.md: theta_B <= 0.73702 at the point Pi_M itself, by the constant-gamma kernel bound; the through-zero row'
   ' above is the TZ1\' bound, uniform on the ball)')
pr('[anchored priors in B_M] Delta_{Pi_M,p}(-1) = -(1 - D_M)(1 + k p) <= 0 for |p| <= Pbar, and |Delta_{P,p} - Delta_{Pi_M,p}| <= a r,'
   ' so an anchored prior of P in B_M has A0 in (0, a r] = (0, %s r]: only the sliver / switch-layer regime.' % nf(a, 6))
pr('[epsilon IF anchored rows <= through-zero rows]  eps(r) = max eps with theta(q_M+eps) r + (psi_c - psi_u) eps <= r'
   ' and S2(q_M + eps) <= M  [conditional; NOT certified]:')
for (r, M, N, th, s2) in tab:
    rr = iv.mpf(r); MM = iv.mpf(M)
    # theta(q) = q Nc + (1-q) N increasing in q; solve (1 - theta(qM + e)) r = dpsi e  ->  e = (1 - thM) r / (dpsi + (Nc - N) r)
    e = (1 - th) * rr / (dpsi + (c.Nc - N) * rr)
    okS = U(qM * c.Nc2 * MM + (1 - qM) * rows(r, M)[1] + e * c.Nc2 * MM) <= L(MM)
    pr('  r = %-6s M = %-6s eps = %s  (S2 test %s ; NL cap r < r_NL = 0.379 psi_M = %s: %s)'
       % (r, M, nl(e, 4), okS, nf(iv.mpf('0.379') * psiM, 4), U(rr) < L(iv.mpf('0.379') * psiM)))
pr('[what is still needed] the anchored rows on B_M: sup over A0 in (0, a r] and Dl in [D_M - b r, D_M + b r] of the engine'
   ' bounds TV0, TV1, TV2 (BOUND3 Prop. 4 + CLOSE45 Prop. S, which assume a band near D_L = 0.936: profile tables, lstar = 0.932'
   ' in l5_sliver.layer_constants), and a reference for Lemma REF: on Pi_M the set of anchored priors is EMPTY (d0max = k Pbar - 1 = 0),'
   ' so the shifted linear reference of LEMMAS REF must be replaced by virtual priors p\' > Pbar of the linear field (BOUND2-type'
   ' data N_1ref, N_2, N_3 at D_M); l4_b2_core.Calib asserts d0max > 0 and cannot be used as is.')
pr('[verdict] base point and defect [Proved]; through-zero half [Certified]; anchored half [Open] ; %.0fs' % (time.time() - t0))
open(os.path.join(HERE, 'hp_qm.out'), 'w').write('\n'.join(LOG) + '\n')
