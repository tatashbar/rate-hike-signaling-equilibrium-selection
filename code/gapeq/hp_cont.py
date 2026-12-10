"""hp_cont <f> [M3]: Theorem 7' (H1PROPER.md section 6): the bootstrap of BOUND4 / F95 with q in an interval
Q = [q_N - dq, q_N + dq], plus the X2 contraction and K3 invariance of hp_lip, uniformly in q in Q.

S_q(P) = S_{q_N}(P) + (q - q_N) (Pi_c - Pi_u)[P] is affine in q, and every certified row is affine in q, so the rows
are evaluated with q an mpmath interval.  The defect at the base point is bounded by
    eta(q) <= eta(q_N) + |q - q_N| sup_B ||(Pi_c - Pi_u)[P]||_X.
Tests for all q in Q:  theta(Q) < 1 ; theta(Q) r + eta(Q) <= r ; sup_B ||S_q(P)''|| <= M ; K3(Q) <= M3 ;
theta2(Q) < theta(Q).  We bisect for the largest dq (on a 1e-9 grid in q).
Writes hp_cont_<f>.out.  Run without python -I.
"""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import mpmath as mp
from mpmath import iv
from fractions import Fraction as Fr
import hp_common as H
from hp_common import X, U, L, nf, nl, imax

f = sys.argv[1] if len(sys.argv) > 1 else '0.4'
M3 = iv.mpf(sys.argv[2]) if len(sys.argv) > 2 else iv.mpf({'0.4': 3, '0.6': 10}[f])
LOG = []
def pr(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); LOG.append(s)
t0 = time.time()
c = H.load(f)
D1, D2, Pc1, Pu1 = H.Dq_bounds(c, c.M)
pr('hp_cont f=%s: q_N = %s = %s ; eta(q_N) <= %s ; B: %s ; M3 = %s' % (f, c.q0fr, mp.nstr(mp.mpf(c.q0.a), 12), nf(c.eta), c.rdesc, nf(M3)))
pr('[d/dq] sup_B ||(Pi_c - Pi_u)[P]||_X <= |Pi_c\'| %s + |Pi_u\'| %s = %s ; sup_B ||(Pi_c - Pi_u)[P]\'\'|| <= %s'
   % (nf(Pc1), nf(Pu1), nf(D1), nf(D2)))


def tests(dq):
    Q = c.q0 + iv.mpf([-dq, dq])
    th = imax(H.thetaB(c, Q)[0])
    eta = c.eta + iv.mpf(dq) * D1
    s2 = H.S2sup(c, Q)[0]
    k3 = H.K3sup(c, Q, c.M, M3)[0]
    th2, C21 = H.c21_rows(c, Q, c.M, M3)[:2]
    ok = (U(th) < 1 and U(th * c.r + eta) <= L(c.r) and U(s2) <= L(c.M) and U(k3) <= L(M3) and U(th2) < L(th))
    return ok, dict(Q=Q, th=th, eta=eta, s2=s2, k3=k3, th2=th2, C21=C21)


ok0, R0 = tests(mp.mpf(0))
assert ok0
lo, hi = mp.mpf(0), mp.mpf('1e-3')
assert not tests(hi)[0]
while hi - lo > mp.mpf('1e-9'):
    mid = (lo + hi) / 2
    if tests(mid)[0]: lo = mid
    else: hi = mid
dq = mp.mpf(mp.nstr(lo, 3, min_fixed=-50, max_fixed=50))
if not tests(dq)[0]:
    dq = lo
ok, R = tests(dq)
assert ok
Q = R['Q']; th = R['th']
pr('[Q] dq = %s : Q = [%s, %s]' % (mp.nstr(dq, 6), mp.nstr(mp.mpf(Q.a), 12), mp.nstr(mp.mpf(Q.b), 12)))
pr('  theta(Q) <= %s < 1 ; eta(Q) <= %s ; theta r + eta = %s <= r = %s ; sup||S_q(P)\'\'|| <= %s <= M = %s ;'
   ' K3(Q) <= %s <= M3 ; theta2(Q) <= %s < theta(Q) ; C21(Q) <= %s'
   % (nf(th, 8), nf(R['eta']), nf(th * c.r + R['eta']), nl(c.r), nf(R['s2']), nl(c.M), nf(R['k3']), nf(R['th2'], 8), nf(R['C21'], 8)))
binding = []
_, Rh = tests(dq * mp.mpf('1.01'))
if U(Rh['th'] * c.r + Rh['eta']) > L(c.r): binding.append('contraction radius theta r + eta <= r')
if U(Rh['s2']) > L(c.M): binding.append('M invariance')
if U(Rh['k3']) > L(M3): binding.append('K3 invariance')
pr('  binding test at 1.01 dq: %s' % (', '.join(binding) or 'none of the three (theta / theta2)'))
cw = iv.mpf(L((th - R['th2']) / R['C21']))
lc = H.lam_coeffs(c, Q, c.M, M3)
L21 = imax(lc['oq'] * imax(lc['a11'] + 2 * lc['a12'] / cw, lc['lan']))
D2c = imax(D1, cw * D2)
pr('[Theorem 7\'] for every q in Q: S_q has exactly one fixed point Pi_q in B, Pi_q in B3(M3), and')
pr('  ||Pi_q - Pi_q\'||_X <= %s |q - q\'| ; |Pi_q - Pi_q\'|_c <= %s |q - q\'| (c = %s) ;' % (nf(D1 / (1 - th)), nf(D2c / (1 - th)), nl(cw, 6)))
pr('  q -> Pi_q is C^{1,1} into X, dPi_q/dq = (I - D_q(Pi_q))^{-1} (Pi_c - Pi_u)[Pi_q], with ||(I - D_q)^{-1}||_X <= %s ;'
   ' the remainder uses L21(Q) <= %s' % (nf(1 / (1 - th), 8), nf(L21, 8)))
# corrected M_min at f = 0.6 (see hp_lip NOTE): smallest MM with sup||S(P)''|| <= MM on {||P''|| <= MM} cap B
lo2, hi2 = c.Mhat, c.M
for _ in range(40):
    mid = iv.mpf((U(lo2) + U(hi2)) / 2)
    if U(H.S2sup(c, c.q0, mid)[0]) <= L(mid): hi2 = mid
    else: lo2 = mid
pr('[aside] smallest certified M-invariant level at q_N (per-cell closures): M_min = %s ; hence ||Pi*\'\'|| <= %s' % (nf(hi2, 6), nf(hi2, 6)))
pr('[verdict] PASS ; %.0fs' % (time.time() - t0))
open(os.path.join(HERE, 'hp_cont_%s.out' % f), 'w').write('\n'.join(LOG) + '\n')
