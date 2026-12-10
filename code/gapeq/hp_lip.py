"""hp_lip <f> [M3]: (H1') constants, K3 invariance, X2 contraction on B3, X2-ball existence (H1PROPER.md sections 2-5).

f in {0.4, 0.6}.  B = bootstrap ball (BOUND4 / F95), B3 = {P in B : ||P'''|| <= M3}; default M3 = 3 (f = 0.4), 10 (0.6).
Prints and writes hp_lip_<f>.out:
  [repro]     the certified rows theta_B, sup||S''|| at q_N (reassembled with q free; asserted against the .out files)
  [Lambda]    the bilinear bound of Theorem H1': (1-q) Lambda(h, g), the X2->X Lipschitz constant L21 of P -> D(P)
              in the weighted norm |.|_c, the Frechet remainder constants and the 3/2-power form (interpolation)
  [K3]        Lemma K3: sup_{B3} ||S(P)'''|| <= K3 <= M3 (invariance of B3), and the smallest certified level M3_min
  [X2]        theta2, C21, c on B3(M, M3) and the X2 contraction factor of S on B3
  [X2 ball]   existence-uniqueness in {|P - Pihat|_c <= r2, ||P'''|| <= M3} without the B-bootstrap
Run without python -I.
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
c = H.load(f); q = c.q0
pr('hp_lip f=%s: q_N = %s, psi_hat = %s ; B: %s ; B3: ||P\'\'\'|| <= M3 = %s ; ||Pihat\'\'\'|| = %s'
   % (f, c.q0fr, c.C.psi, c.rdesc, nf(M3), nf(c.M3hat)))
assert U(c.M3hat) <= L(M3) and U(c.Mhat) <= L(c.M)

# ------------------------------------------------------------------ [repro]
th, thtz, than = H.thetaB(c, q)
s2, s2tz, s2an = H.S2sup(c, q)
pr('[repro] theta_B = max(tz %s, an %s) <= %s (printed %s) ; sup||S\'\'|| <= max(tz %s, an %s) (printed %s, %s)'
   % (nf(thtz, 8), nf(than, 8), nf(th, 8), nf(c.thX_pr, 8), nf(s2tz), nf(s2an), nf(c.S2_pr[0]), nf(c.S2_pr[1])))
assert U(th) <= U(c.thX_pr) * (1 + mp.mpf('1e-9'))
assert U(s2tz) <= U(c.S2_pr[0]) * (1 + mp.mpf('1e-6'))
if U(s2an) > U(c.S2_pr[1]) * (1 + mp.mpf('1e-6')):
    pr('  NOTE: the anchored invariance term of the printed .out (%s) is BELOW our cell-by-cell value %s. In f9_x2.py the'
       ' closure S2an(MM) is defined in a loop and binds Tan, eg, e1, TV1gt late (all cells use the LAST cell\'s values).'
       ' We bind them per cell. The certified conclusion is unchanged: %s <= M = %s.' % (nf(c.S2_pr[1]), nf(s2an), nf(s2an), nl(c.M)))
assert U(s2) <= L(c.M)
thX = iv.mpf(U(th))

# ------------------------------------------------------------------ [X2] theta2, C21, c on B3(M, M3)
th2, C21, th2tz, th2an, C21tz, C21an, T = H.c21_rows(c, q, c.M, M3)
assert U(th2) < L(thX)
cw = iv.mpf(L((thX - th2) / C21))
pr('[X2] on B3(M2 = M, M3): theta2 = max(tz %s, an %s) <= %s ; C21 = max(tz %s, an %s) <= %s ; c = (theta_B - theta2)/C21 >= %s'
   % (nf(th2tz, 8), nf(th2an, 8), nf(th2, 8), nf(C21tz, 8), nf(C21an, 8), nf(C21, 8), nl(cw, 8)))
pr('  TZ3 on the band (M2 = M, M3): L1 = %s, L2 = %s, ell1 = %s, ell2 = %s, T_tz = %s'
   % (nf(T.L1), nf(T.L2), nf(T.ell1), nf(T.ell2), nf(T.Ttz, 8)))
pr('  X2 contraction factor of S on B3 (mean value in X: Theorem MV; in the second derivative: theta2 ||g\'\'|| + C21 ||g\'||):'
   ' |S(P1) - S(P0)|_c <= %s |P1 - P0|_c ; ||(I - D(P))^{-1}||_{X2} <= %s' % (nf(thX, 8), nf(1 / (1 - thX), 8)))

# ------------------------------------------------------------------ [Lambda] Theorem H1'
lc = H.lam_coeffs(c, q, c.M, M3)
oq = lc['oq']
a11, a12, a22, lan = lc['a11'], lc['a12'], lc['a22'], lc['lan']
assert U(a22) == 0
pr('[Lambda] through-zero (TZ3 on B3): Lambda_tz <= %s ||h\'|| ||g\'|| + %s (||h\'|| ||g\'\'|| + ||h\'\'|| ||g\'||) + %s ||h\'\'|| ||g\'\'||'
   % (nf(a11, 8), nf(a12, 8), nf(a22)))
pr('  anchored (BOUND3 Thm 5 form, engine sups std (a, b)): Lambda_an <= rho [kappa A2 TV2 + 2 beta TV1] ||h\'|| ||g\'|| <= %s ||h\'|| ||g\'||'
   % nf(lan, 8))
A11 = imax(a11, lan)
L21 = oq * imax(a11 + 2 * a12 / cw, lan)
L21X = oq * imax(a11 + a12 / cw, lan)       # for h in X2, g measured by ||g'|| + ... (not used)
pr('  => for P0, P1 in B3, h in X2: ||(D(P1) - D(P0)) h||_X <= (1-q)[%s ||h\'|| ||g\'|| + %s (||h\'|| ||g\'\'|| + ||h\'\'|| ||g\'||)]'
   % (nf(A11, 8), nf(a12, 8)))
pr('  => P -> D(P) is Lipschitz from (B3, |.|_c) to L(X2, X): L21 = (1-q) max(a11 + 2 a12/c, Lambda_an) <= %s' % nf(L21, 8))
R2 = oq * A11 / 2; R11 = oq * a12
pr('[Frechet] ||S(P+g) - S(P) - D(P) g||_X <= %s ||g\'||^2 + %s ||g\'|| ||g\'\'||  <= (L21/2) |g|_c^2 = %s |g|_c^2'
   % (nf(R2, 8), nf(R11, 8), nf(L21 / 2, 8)))
# interpolation on B3: ||g'''|| <= 2 M3, ||g''|| <= 2 sqrt(||g'|| ||g'''||) + (4/Pbar) ||g'||
c32 = R11 * 2 * iv.sqrt(2 * M3); c2 = R2 + R11 * 4 / c.Pbar
pr('  interpolation (Landau on [-Pbar, Pbar], ||g\'\'\'|| <= 2 M3): ||g\'\'|| <= 2 sqrt(2 M3 ||g\'||) + (4/Pbar) ||g\'||, so'
   ' ||S(P+g) - S(P) - D(P) g||_X <= %s ||g||_X^{3/2} + %s ||g||_X^2  (P, P+g in B3)' % (nf(c32, 8), nf(c2, 8)))
h12 = oq * a12 * 2 * iv.sqrt(2 * M3)
pr('  and ||(D(P1) - D(P0)) h||_X <= [%s ||g||_X^{1/2} + %s ||g||_X] max(||h\'||, ||h\'\'||): D is 1/2-Hoelder'
   ' (B3, X) -> L(X2, X)' % (nf(h12, 8), nf(oq * (A11 + a12 * 4 / c.Pbar) + oq * a12, 8)))

# ------------------------------------------------------------------ [K3]
k3, k3tz, k3an = H.K3sup(c, q, c.M, M3)
okK3 = U(k3) <= L(M3)
pr('[K3] sup_{B3} ||S(P)\'\'\'|| <= q Nc3 M + (1-q) max(K3_tz, K3_an) = %s + (1-q) max(%s, %s) <= %s vs M3 = %s : %s'
   % (nf(q * c.Nc3 * c.M), nf(k3tz), nf(k3an), nf(k3), nf(M3), okK3))
pr('  Nc3 = [(1+beta+sigma kappa) rho^2 + beta rho^5] ||f_e\'||_1 <= %s (||f_e\'||_1 = 2 f_e(0) = 10/3)' % nf(c.Nc3))
lo, hi = iv.mpf(c.M3hat), M3
if U(H.K3sup(c, q, c.M, lo)[0]) <= L(lo):
    hi = lo
else:
    for _ in range(40):
        mid = iv.mpf((U(lo) + U(hi)) / 2)
        if U(H.K3sup(c, q, c.M, mid)[0]) <= L(mid): hi = mid
        else: lo = mid
pr('  smallest certified invariant level (bisection): K3(M3*) <= M3* for M3* = %s ; hence ||Pi*\'\'\'|| <= %s' % (nf(hi, 6), nf(hi, 6)))
M3min = hi

# ------------------------------------------------------------------ [X2 ball]
dd2b = H.S2sup(c, q, c.Mhat)[0] + c.Mhat           # ||S(Pihat)''|| + ||Pihat''||, Pihat in {||P''|| <= Mhat}
dd2 = imax(iv.mpf(min(U(dd2b), U(c.dd2))))
d2 = imax(c.eta, cw * dd2)
r2 = d2 / (1 - thX)
okb = U(r2) <= L(c.r) and U(c.Mhat + r2 / cw) <= L(c.M)
pr('[X2 ball] |S(Pihat) - Pihat|_c <= max(eta %s, c ||delta\'\'|| %s) = %s (||delta\'\'|| <= %s) ; r2 = d/(1 - theta_B) <= %s ;'
   ' r2 <= r: %s ; ||Pihat\'\'|| + r2/c = %s <= M: %s  -> %s'
   % (nf(c.eta), nf(cw * dd2), nf(d2), nf(dd2), nf(r2), U(r2) <= L(c.r), nf(c.Mhat + r2 / cw), U(c.Mhat + r2 / cw) <= L(c.M),
      'PASS' if okb else 'FAIL'))
if okb:
    pr('  => S has exactly one fixed point in {|P - Pihat|_c <= r2, ||P\'\'\'|| <= M3}; |Pi* - Pihat|_c <= %s, ||Pi*\'\' - Pihat\'\'|| <= %s'
       % (nf(r2), nf(r2 / cw)))
else:
    pr('  (fails: the X2 ball must sit inside B, i.e. r2 <= min(r, c (M - ||Pihat\'\'||)) = %s, but d/(1-theta_B) >= eta/(1-theta_B) = %s)'
       % (nl(iv.mpf(min(L(c.r), L(cw * (c.M - c.Mhat))))), nf(c.eta / (1 - thX))))
pr('[NK in X2] classical NK needs a Lipschitz bound of P -> D(P) in L(X2, X2); at through-zero priors the variation of (D h)\'\''
   ' contains D^4 V and second-derivative envelopes of G_g and of the h-slots (h\'\'\' enters) (loss of one derivative), so L(X2,X2) Lipschitz is [Open]; the X2'
   ' contraction above gives the existence-uniqueness that NK would give.')
ok = U(thX) < 1 and okK3
pr('[verdict] theta_B < 1, theta2 < theta_B, K3 <= M3: %s -> S is a |.|_c contraction of B3 into itself; Pi* in B3(M3* = %s);'
   ' (H1\') constants certified ; X2 ball: %s ; %.0fs' % (ok, nf(M3min, 6), 'PASS' if okb else 'FAIL', time.time() - t0))
open(os.path.join(HERE, 'hp_lip_%s.out' % f), 'w').write('\n'.join(LOG) + '\n')
