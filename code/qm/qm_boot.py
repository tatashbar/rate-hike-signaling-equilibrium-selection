"""qm_boot <r1> [<r2> ...]: the bootstrap of RESULT Thm 7 at q_M (QM.md section 4), calibration B = (0.8, 0.5, 1), n = 5.

Ball B_M(r, M) = {P odd : ||P - Pi_M||_X <= r, ||P''|| <= M}, Pi_M = psi_M p, psi_M = 5/198, q in Q = [q_M, q_M + eps].
Rows (every row affine in q, written as N + q (N_c - N) so that q occurs once):
  through-zero priors: N_tz^U, S2_tz^U  (hp_qm.rows formulas: TZ1'/TZ3 on the band D_M -+ b r)        [Certified]
  anchored priors (A0 in (0, a r]):  Lemma REF with the VIRTUAL reference Delta_ref(m) = (1 - D_M)(m - 1) - A0
     (linear field of slope 1 - D_M anchored at the same A0; d0 = A0/(1 - D_M) <= a r/(1 - D_M)),
     BOUND2 data N1ref, N2, N3 at D_M from qm_b2_DM.json (cells covering d0 <= a r/(1 - D_M)),
     engine sups TV0, TV1 (std), TV2 (mix2), TV1 (gt, per M) from qm_anch_<r>.json:
       T_an = min(N1ref + r TV1std, TV0std),  e1(A, B) = (A N3 + B N2)/(1 - D_M) + a r TV2mix2 A,
       N_an^U = beta rho T_an + rho kappa |c| e1(a, b) + rho kappa TV1std eps_g,
       S2_an^U(M) = rho^2 (beta T_an M + kappa (c^2 e1(1, 0) + 2|c| e1(eps_g, b M) + TV1gt eps_g)),
     |c| = (beta/kappa) psi_M, eps_g = (beta/kappa) r.  (Per-row closures bind by value: no late binding.)
Tests on Q: theta(Q) < 1 ; theta(Q) r + eta(Q) <= r with eta(q) = (q - q_M)(psi_c - psi_u) EXACT (hp_qm (b));
            S2(Q) <= M ; caps r < psi_M (NL) and r < ((1 + sigma kappa) - beta rho) psi_M/(1 + sigma kappa + beta rho) (G' > 0).
Then S_q has exactly one fixed point Pi_q in B_M(r, M) for every q in Q, and ||Pi_q - Pi_q'||_X <= D_B |q - q'|/(1 - theta).
Writes qm_boot.out and qm_boot.json.  Runs with python3 -I from any folder.
"""
import os, sys, time, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(1, os.path.join(HERE, '..', 'gapeq'))
sys.dont_write_bytecode = True
import mpmath as mp
from mpmath import iv
from fractions import Fraction as Fr
import hp_common as H
from hp_common import X, U, L, nf, nl, imax, Band, TZ3, lamstar
import qm_b2
LOG = []
def pr(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); LOG.append(s)
t0 = time.time()
c = H.load('0.4')                      # calibration constants, C_W, N_c, N_c2 only (P- and q-free)
be, ka, rho, s_, sig, bk, a, b = c.be, c.ka, c.rho, c.s_, c.sig, c.bk, c.a, c.b
from l4_b2_core import BETA, KAPPA, SIGMA, RHO, S_, PBAR
DMf = 1 - RHO * (1 - S_); psiMf = KAPPA * (DMf / S_ - 1) / (BETA * RHO)
assert DMf == Fr(9, 10) and psiMf == Fr(5, 198)
DM = X(DMf); psiM = X(psiMf); cM = 1 - DM
R = lamstar(DM)
psiu = be * rho * R * psiM
psic = c.A1c * rho * psiM - be * rho ** 2 * psiM + ka
qM = (psiM - psiu) / (psic - psiu)
dpsi = psic - psiu
cabs = bk * psiM
capNL = iv.mpf(L(imax(iv.mpf(0), iv.mpf(min(L(X(Fr(5, 99)) - psiM), L(psiM))))))
capG = iv.mpf(L(((1 + sig * ka) * psiM - be * rho * psiM) / (1 + sig * ka + be * rho)))
pr('qm_boot: D_M = 9/10, psi_M = 5/198, q_M = %s, psi_c - psi_u = %s ; caps: NL r < %s, G\'>0 r < %s'
   % (mp.nstr(mp.mpf(qM.a), 12), nf(dpsi, 10), nl(capNL, 8), nl(capG, 8)))
pr('  N_c <= %s, N_c2 <= %s (l4_b2_cert_0.4.out, P- and q-free)' % (nf(c.Nc, 8), nf(c.Nc2, 8)))
B2 = __import__('json').load(open(os.path.join(HERE, 'qm_b2_DM.json')))
assert Fr(B2['D']) == DMf


def tz_rows(r, M):
    """= hp_qm.rows (copied; hp_qm itself is a script and is not imported)."""
    Bd = Band(DM - b * r, DM + b * r)
    T = TZ3(Bd, bk * rho ** 2 * c.CW * M, iv.mpf(0))
    eg = bk * r; bM = b * M
    V = lambda Ei, Ej: ka * T.D2(Ei, Ej)
    Z = iv.mpf(0); one = (iv.mpf(1), Z, Z)
    NtzU = be * rho * T.Ttz + rho * (cabs * V((a, b, Z), one) + V((a, b, Z), (eg, bM, Z)))
    S2U = rho ** 2 * (be * T.Ttz * M + cabs ** 2 * V(one, one) + 2 * cabs * V(one, (eg, bM, Z)) + V((eg, bM, Z), (eg, bM, Z)))
    return NtzU, S2U, T.Ttz


def an_rows(r, J, Mkey, M):
    """anchored U-parts from the engine sups J (qm_anch json) and the b2 data at D_M; all values bound by argument."""
    d0v = float(U(a * r / cM)) * (1 + 1e-12)
    D = qm_b2.rows_upto(B2, d0v)
    N1ref = H.up_str('%.15e' % D['N1']); N2 = H.up_str('%.15e' % D['N2']); N3 = H.up_str('%.15e' % D['N3'])
    sp = J['sup']
    TV0 = iv.mpf(sp['std']['TV0']); TV1 = iv.mpf(sp['std']['TV1']); TV2 = iv.mpf(sp['mix2']['TV2'])
    TV1gt = iv.mpf(sp['gt_%s' % Mkey]['TV1'])
    eg = bk * r
    assert J['eps_g'] >= float(U(eg)) * (1 - 1e-12)
    assert J['env']['gt_%s' % Mkey][1] >= float(U(b * M)) * (1 - 1e-12)
    assert J['A0max'] >= float(U(a * r))
    Tan = iv.mpf(min(U(N1ref + r * TV1), U(TV0)))
    def e1(A, Bv, _N3=N3, _N2=N2, _TV2=TV2, _r=r):
        return (A * _N3 + Bv * _N2) / cM + a * _r * _TV2 * A
    NanU = be * rho * Tan + rho * ka * cabs * e1(a, b) + rho * ka * TV1 * eg
    S2anU = rho ** 2 * (be * Tan * M + ka * (cabs ** 2 * e1(1, 0) + 2 * cabs * e1(eg, b * M) + TV1gt * eg))
    return dict(NanU=NanU, S2anU=S2anU, Tan=Tan, d0v=d0v, N1ref=N1ref, TV0=TV0, TV1=TV1, TV2=TV2, TV1gt=TV1gt)


def certify(r, M, NU, S2U, Tmax):
    """largest eps (rounded down, verified with q = [q_M, q_M + eps] as an interval) for one (r, M)."""
    thM = NU + qM * (c.Nc - NU)
    if U(thM) >= 1:
        return None
    e = (1 - thM) * r / (dpsi + (c.Nc - NU) * r)
    s2M = S2U + qM * (c.Nc2 * M - S2U); den = c.Nc2 * M - S2U
    if U(s2M) > L(M):
        return None
    if L(den) > 0:
        e = iv.mpf(min(L(e), L((M - s2M) / den)))
    eps = Fr(mp.nstr(mp.mpf(L(e)) * (1 - mp.mpf('1e-6')), 8))
    Q = iv.mpf([L(qM), U(qM + X(eps))])
    th = NU + Q * (c.Nc - NU)
    eta = (Q - qM) * dpsi
    s2 = S2U + Q * (c.Nc2 * M - S2U)
    ok = U(th) < 1 and U(th * r + eta) <= L(r) and U(s2) <= L(M) and U(r) < L(capNL) and U(r) < L(capG)
    pmx = psiM + r; pmn = psiM - r
    DB = (c.A1c * rho * pmx - be * rho ** 2 * pmn + ka) + ka * rho * Tmax * bk * pmx
    return dict(eps=eps, ok=ok, Q=Q, th=th, lhs=th * r + eta, s2=s2, DB=DB, Lip=DB / (1 - th))


res = []
for tag in sys.argv[1:]:
    J = json.load(open(os.path.join(HERE, 'qm_anch_%s.json' % tag)))
    assert J['ok'], 'engine run %s not ok' % tag
    rfr = Fr(J['r']); r = X(rfr)
    pr('[r = %s] engine sups: TV0 %.9g TV1 %.9g TV2mix2 %.9g ; l* = %.6f ; band [%.10f, %.10f]'
       % (rfr, J['sup']['std']['TV0'], J['sup']['std']['TV1'], J['sup']['mix2']['TV2'], J['lstar'], J['Dm'], J['Dp']))
    for Mk in J['Ms']:
        M = X(Fr(Mk))
        NtzU, S2tzU, Ttz = tz_rows(r, M)
        A = an_rows(r, J, Mk, M)
        NU = imax(NtzU, A['NanU']); S2U = imax(S2tzU, A['S2anU']); Tmax = imax(Ttz, A['Tan'])
        C = certify(r, M, NU, S2U, Tmax)
        line = ('  M = %-8s N_tz^U %s N_an^U %s (T_an %s, d0 <= %.3e) S2^U tz %s an %s' %
                (Mk, nf(NtzU, 7), nf(A['NanU'], 7), nf(A['Tan'], 8), A['d0v'], nf(S2tzU, 5), nf(A['S2anU'], 5)))
        if C is None:
            pr(line + ' -> no eps (theta(q_M) >= 1 or S2(q_M) > M)')
            continue
        pr(line)
        pr('      eps = %s : Q = [%s, %s], theta(Q) <= %s, theta r + eta <= %s <= r = %s, S2(Q) <= %s <= M, D_B <= %s,'
           ' Lip <= %s : %s' % (C['eps'], mp.nstr(L(C['Q']), 12), mp.nstr(U(C['Q']), 12), nf(C['th'], 8), nf(C['lhs'], 8),
                                 mp.nstr(L(r), 6), nf(C['s2'], 6), nf(C['DB'], 7), nf(C['Lip'], 6), 'CERTIFIED' if C['ok'] else 'FAIL'))
        res.append(dict(r=str(rfr), M=Mk, eps=str(C['eps']), ok=C['ok'], theta=float(U(C['th'])), Lip=float(U(C['Lip'])),
                        qhi=float(U(C['Q'])), NtzU=float(U(NtzU)), NanU=float(U(A['NanU']))))
good = [x for x in res if x['ok']]
if good:
    w = max(good, key=lambda x: Fr(x['eps']))
    pr('[best] r = %s, M = %s: eps = %s (= %.4e), Q = [q_M, %.10f], theta(Q) <= %.6f, Lip <= %.4f'
       % (w['r'], w['M'], w['eps'], float(Fr(w['eps'])), w['qhi'], w['theta'], w['Lip']))
    pr('[compare] gap q_bar - q_M ~ 0.094 ; q_N(0.4) interval width 6.2e-6 ; q_N(0.6) interval width 5.8e-6')
pr('[verdict] %s ; %.0fs' % ('Thm 7 at q_M CERTIFIED on [q_M, q_M + eps]' if good else 'no certified eps', time.time() - t0))
json.dump(res, open(os.path.join(HERE, 'qm_boot.json'), 'w'), indent=0)
open(os.path.join(HERE, 'qm_boot.out'), 'w').write('\n'.join(LOG) + '\n')
