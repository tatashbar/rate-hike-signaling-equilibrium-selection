"""l5_b4_x2 <f>: l4_b4_x2 with the anchored engine sups extended to the sliver 0 < A0 <= 1e-12 (CLOSE45.md S5):
every sup is max(l4_b4_anch_<f>.json, l5_sliver_<f>.json) (same envelopes, same delta-ball); eps0, eta, caps are read
from l5_b3_nk2.out.  Writes l5_b4_x2_<f>.out.

Docstring of l4_b4_x2 <f>: b4_x2 on the rigorous-libm chain (CLOSE45.md S4): reads l4_b2_cert_<f>.out, l4_b3_nk2.out,
l4_b4_anch_<f>.json and b4_cw.out (pure interval arithmetic, unchanged); imports l4_b1_core / l4_b2_core / l4_b3_core.
Writes l4_b4_x2_<f>.out.

Original docstring: b4_x2 <f>: assembly of BOUND4.md (the W^{2,infty} bootstrap), outward-rounded interval arithmetic (mpmath.iv).

Inputs (all certified upstream, read from their .out/.json files; printed values are rounded OUTWARD by one unit
of their last printed digit before use):
  b2_cert_<f>.out   BOUND2: R, max negmass(k), B*, max t1, max N3 = |d_m0 T|, N_c, inf int min(A_c, B_c)
  b3_nk2.out        eps0 = ||Pihat' - psi_hat||, eta = ||(S(Pihat) - Pihat)'||  (BOUND1/BOUND3)
  b4_cw.out         C_W (Lemma W)
  b4_anch_<f>.json  anchored-engine sups at the BOUND4 envelopes (b3_core, BOUND3 Prop. 4)
  b1_core.Model     the exact rational spline Pihat -> ||Pihat''|| (scaled units = 2 x paper units)

Computes, for the set  B = { P odd : ||P - Pihat||_X <= r, ||P''||_inf <= M }  (r = delta - eps0):
  (1) through-zero constants of Lemmas TZ1-TZ2 (band, decay exponents, lambda' bound, first/second variations);
  (2) theta_B >= sup_{P in B} ||D(P)||_X, split into through-zero and anchored priors (no (TZ) hypothesis);
  (3) the contraction test eta <= (1 - theta_B) r;
  (4) the K_M invariance test sup_{P in B} ||S(P)''|| <= M;
  (5) theta2 (coefficient of ||h''|| in (D h)''), C21 at anchored priors, the X2 inverse bound (Lemma 9);
  (6) the defect in X2: ||delta''|| <= ||S(Pihat)''|| + ||Pihat''||.
Writes b4_x2_<f>.out.
"""
import os, sys, re, json, time
import mpmath as mp
from mpmath import iv
from fractions import Fraction as Fr
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
iv.dps = 40
f = sys.argv[1] if len(sys.argv) > 1 else '0.4'
OUT = os.path.join(HERE, 'l5_b4_x2_%s.out' % f)
LOG = []
def pr(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); LOG.append(s)
def X(q):
    q = Fr(q); return iv.mpf(q.numerator) / q.denominator
def up_str(s):
    """outward (upper) rounding of a printed decimal: add one unit of the last printed digit."""
    s = s.strip(); m = re.match(r'^([0-9.]+)(e[-+]?\d+)?$', s)
    mant, ex = m.group(1), m.group(2) or 'e0'
    nd = len(mant.split('.')[1]) if '.' in mant else 0
    return iv.mpf(mant + ex) + iv.mpf('1e%d' % (int(ex[1:]) - nd))
def dn_str(s):
    s = s.strip(); m = re.match(r'^([0-9.]+)(e[-+]?\d+)?$', s)
    mant, ex = m.group(1), m.group(2) or 'e0'
    nd = len(mant.split('.')[1]) if '.' in mant else 0
    return iv.mpf(mant + ex) - iv.mpf('1e%d' % (int(ex[1:]) - nd))
def U(x):   # upper end as mpf
    return mp.mpf(x.b)
def L(x):
    return mp.mpf(x.a)
def nf(x, d=6):
    return mp.nstr(U(x), d)

t0 = time.time()
from l4_b2_core import Calib, BETA, KAPPA, SIGMA, RHO, S_, PBAR
from l4_b3_core import Ball
C = Calib(f)
J = json.load(open(os.path.join(HERE, 'l4_b4_anch_%s.json' % f)))
delta = Fr(J['delta']); Mfr = Fr(J['M'])
Bl = Ball(f, delta)
q = X(C.q); oq = 1 - q; be = X(BETA); ka = X(KAPPA); rho = X(RHO); s_ = X(S_); sig = X(SIGMA)
psi = X(C.psi); DL = X(C.Dfr)
bk = be / ka
a = bk * X(PBAR); b = bk * s_ * rho; cabs = bk * psi
dl = X(delta); M = X(Mfr); eps_g = bk * dl; bM = b * M
pr('b4_x2 f=%s: q=%s psi_hat=%s D_L=%s ; delta=%s, M=%s (scaled units)' % (f, C.q, C.psi, nf(DL, 12), delta, Mfr))

# ------------------------------------------------------------------ upstream certified numbers
t2 = open(os.path.join(HERE, 'l4_b2_cert_%s.out' % f)).read()
Rint = re.search(r'R = \[([0-9.e-]+), ([0-9.e-]+)\]', t2)
R_hi = iv.mpf(Rint.group(2)) + iv.mpf('1e-15')
negm = up_str(re.search(r'max negmass ([0-9.e-]+)', t2).group(1))
Bst = up_str(re.search(r'B\* <= ([0-9.e-]+)', t2).group(1))
t1m = up_str(re.search(r'max t1 ([0-9.e-]+)', t2).group(1))
N3 = up_str(re.search(r'max N3 ([0-9.e-]+)', t2).group(1))
Nc = up_str(re.search(r'N_c = sup_p .*?<= ([0-9.e-]+)', t2).group(1))
minc = dn_str(re.search(r'inf_p int min\(A_c, B_c\) >= ([0-9.e-]+)', t2).group(1))
N1ref = R_hi + 2 * negm           # int|k| + c0 <= T + 2 neg(k) <= R + 2 neg  (BOUND2 Lemma 2(c))
N2 = Bst + t1m                    # int |d_m0 K| <= B* + t1  (BOUND2 Lemma 3)
tn = open(os.path.join(HERE, 'l5_b3_nk2.out')).read()
blk = tn.split('f = %s:' % f)[1]
eps0 = up_str(re.search(r'eps0 <= ([0-9.e-]+)', blk).group(1))
eta = up_str(re.search(r'eta <= ([0-9.e-]+)', blk).group(1))
_mc = re.search(r'caps ([0-9.e-]+)\)', blk)
cap = dn_str(_mc.group(1)) if _mc else None     # NL/G'>0 radius cap (not printed by b3_nk2 when NK failed)
CW = up_str(re.search(r'C_W <= ([0-9.e-]+)', open(os.path.join(HERE, 'b4_cw.out')).read()).group(1))
pr('  BOUND2 (Pi_L): int|k|+c0 <= %s, N2 <= %s, N3 = |d_m0 T| <= %s, N_c <= %s, inf int min(A_c,B_c) >= %s'
   % (nf(N1ref, 10), nf(N2, 8), nf(N3, 6), nf(Nc, 10), mp.nstr(L(minc), 10)))
pr('  BOUND1/3: eps0 = ||Pihat\'-psi_hat|| <= %s, eta = ||delta\'|| <= %s ; NL/G\'>0 caps r < %s ; C_W <= %s'
   % (nf(eps0), nf(eta), mp.nstr(L(cap), 6) if cap is not None else 'n/a (not in b3_nk2.out)', nf(CW, 10)))
# ||Pihat''|| exactly from the rational spline (paper units -> scaled: factor 2)
from l4_b1_core import Model
Mo = Model(f)
_cc = [c + [Fr(0)] * (4 - len(c)) for c in Mo.Pi.c]; assert all(len(c) == 4 for c in _cc)   # cubic pieces
M2p = max(max(abs(2 * c[2]), abs(2 * c[2] + 6 * c[3] * Mo.Pi.hs)) for c in _cc)   # |Pi''| linear on each piece
Mhat = X(2 * M2p)
assert Fr(Mo.psi) == Fr(C.psi)
pr('  ||Pihat\'\'||_inf = %s (scaled, exact rational spline; = 2 x paper units)' % nf(Mhat, 8))

r = dl - eps0
assert L(r) > 0
pr('  ball: r = delta - eps0 = %s ; every P in B has ||P - Pi_L||_X <= delta' % nf(r, 8))

# ------------------------------------------------------------------ engine (anchored) numbers
sup = J['sup']
_JS = json.load(open(os.path.join(HERE, 'l5_sliver_%s.json' % f)))
assert _JS['ok'] and _JS['b4']['delta'] == J['delta'] and _JS['b4']['M'] == J['M']
for _k in sup:
    assert all(abs(_x - _y) <= 1e-15 * abs(_y) for _x, _y in zip(_JS['b4']['env'][_k], J['env'][_k])), _k
    for _q in ('TV0', 'TV1', 'TV2'):
        sup[_k][_q] = max(sup[_k][_q], _JS['b4']['sup'][_k][_q])
pr('  anchored sups over A0 in (0, A0max]: max of l4_b4_anch (A0 >= 1e-12) and l5_sliver (0 < A0 <= 1e-12)')
TV0s = iv.mpf(sup['std']['TV0']); TV1s = iv.mpf(sup['std']['TV1']); TV2s = iv.mpf(sup['std']['TV2'])
TV1seg = iv.mpf(sup['seg']['TV1']); TV2mixu = iv.mpf(sup['mix']['TV2'])
TV1gt = iv.mpf(sup['gt']['TV1']); TV1gp = iv.mpf(sup['gp']['TV1'])
assert J['ok']
# envelope consistency: the engine ran at (eps_g, bM) and (|c|+eps_g, bM) at least as large as needed
assert J['env']['gt'][0] >= float(U(eps_g)) * (1 - 1e-12) and J['env']['gt'][1] >= float(U(bM)) * (1 - 1e-12)
pr('  engine (ball delta): TV0 <= %.6g, TV1(a,b) <= %.6g, TV2(a,b) <= %.6g, TV1(2a,b) <= %.6g, TV2(1,b/2a) <= %.6g,'
   ' TV1(eps_g,bM) <= %.6g, TV1(|c|+eps_g,bM) <= %.6g' % (sup['std']['TV0'], sup['std']['TV1'], sup['std']['TV2'],
                                                         sup['seg']['TV1'], sup['mix']['TV2'], sup['gt']['TV1'], sup['gp']['TV1']))

# ------------------------------------------------------------------ through-zero constants (Lemmas TZ1, TZ2)
def lamstar(D):
    sq = iv.sqrt(1 + 4 * D - 4 * D * D)
    return ((1 - 2 * D) + sq) / (4 * (1 - D))
def dlamstar(D):
    sq = iv.sqrt(1 + 4 * D - 4 * D * D)
    num = (-2 + (4 - 8 * D) / (2 * sq)) * 4 * (1 - D) + 4 * ((1 - 2 * D) + sq)
    return num / (16 * (1 - D) ** 2)
Dm = X(Bl.Dmfr); Dp = X(Bl.Dpfr); Dband = iv.mpf([L(Dm), U(Dp)])
cm = 1 - Dp; cp = 1 - Dm
llo = iv.mpf(L(lamstar(Dm))); lhi = iv.mpf(U(lamstar(Dp)))
xlo = 2 * llo - 1; xhi = 2 * lhi - 1
assert L(xlo) > 0
Blo = 1 + Dm * (1 / xhi ** 2 - 1); Bhi = 1 + Dp * (1 / xlo ** 2 - 1)
g = Blo / cp                                    # decay exponent of the mu-propagator
gp_ = Dm / (xhi ** 2 * cp)                       # decay exponent of the v-propagator (alpha_lo)
Kp = (Dp / (xlo ** 2 * cm)) / gp_                # alpha_hi / alpha_lo
PhiDhi = llo + (1 - llo) / xlo; bhi = (1 - llo) / xlo
dls = dlamstar(Dband); Lam1 = iv.mpf(max(abs(L(dls)), abs(U(dls))))
LD = bk * rho ** 2 * CW * M                      # |Dl'| <= (beta/kappa) rho^2 C_W ||P''||   (Lemma W)
ell1 = Bhi * Lam1 * LD / ((1 + g) * cm)          # |lambda'| <= ell1 on through-zero paths (Lemma TZ1(b))
def mfun(A, Bv, ell=None):
    ell = ell1 if ell is None else ell
    return (PhiDhi * Bv + ell * A) / (cm * g)
def V12(A1, B1, A2, B2, ell=None):
    m1 = mfun(A1, B1, ell); m2 = mfun(A2, B2, ell)
    sr = (m1 * B2 + m2 * B1) / xlo ** 2 + 4 * Dp * m1 * m2 / xlo ** 3
    ss = Dp * (m1 * A2 + m2 * A1) / (xlo ** 2 * cm)
    return ka * (2 * sr / (gp_ + 1) + ss / gp_)
Ttz = bhi + PhiDhi + 2 * ell1 / xlo ** 2
pr('[TZ constants] Dl in [%s, %s]; lambda in [%s, %s]; x in [%s, %s]' % (mp.nstr(L(Dm), 10), nf(Dp, 10), mp.nstr(L(llo), 10), nf(lhi, 10), mp.nstr(L(xlo), 10), nf(xhi, 10)))
pr('  -Phi_lambda in [%s, %s]; g = %s; g\' = alpha_lo = %s; alpha_hi/alpha_lo = %s; Phi_D <= %s; b <= %s; |lambda*\'| <= %s'
   % (mp.nstr(L(Blo), 8), nf(Bhi, 8), mp.nstr(L(g), 8), mp.nstr(L(gp_), 8), nf(Kp, 10), nf(PhiDhi, 10), nf(bhi, 8), nf(Lam1, 8)))
pr('  |Dl\'| <= L_D = %s ; |lambda\'| <= ell1 = %s ; ||T||_TV <= T_tz = %s (Lemma TZ1)' % (nf(LD), nf(ell1), nf(Ttz, 8)))

# ------------------------------------------------------------------ (2) theta_B: slope norm of D(P), P in B
NtzU = be * rho * Ttz + rho * (cabs * V12(a, b, 1, 0) + V12(a, b, eps_g, bM))
Ntz = q * Nc + oq * NtzU
Tan = N1ref + dl * TV1seg                        # ||T_Delta|| <= ||T_ref|| + sup ||DT[H_delta]||
TV2mix = 2 * a * dl * TV2mixu                    # ||D^2T[1, H_delta]|| (bilinearity, t = sqrt(2 a delta))
def e1(A, Bv, dd=None):                          # |<DT_Delta[1], F>|, |F| <= A, |F'| <= Bv (Lemma AN)
    mix = TV2mix if dd is None else 2 * a * dd * TV2mixu
    return (A * N3 + Bv * N2) / (1 - DL) + mix * A
NanU = be * rho * Tan + rho * ka * (cabs * e1(a, b) + TV1s * eps_g)
Nan = q * Nc + oq * NanU
thB = iv.mpf(max(U(Ntz), U(Nan)))            # upper end as a point (outward rounded)
pr('[theta_B] through-zero priors: (1-q)[beta rho T_tz = %s, rho|c|V12(a,b;1,0) = %s, rho V12(a,b;g~) = %s] -> %s'
   % (nf(oq * be * rho * Ttz), nf(oq * rho * cabs * V12(a, b, 1, 0)), nf(oq * rho * V12(a, b, eps_g, bM)), nf(Ntz, 8)))
pr('  anchored priors: (1-q)[beta rho ||T|| = %s, rho kappa |c| e1 = %s, rho kappa TV1 eps_g = %s] -> %s'
   % (nf(oq * be * rho * Tan), nf(oq * rho * ka * cabs * e1(a, b)), nf(oq * rho * ka * TV1s * eps_g), nf(Nan, 8)))
pr('  q N_c = %s ; theta_B = sup_{P in B} ||D(P)||_X <= %s   [Certified; S4, S5 closed in CLOSE45.md]' % (nf(q * Nc, 8), nf(thB, 8)))

# ------------------------------------------------------------------ (3) contraction
rmin = eta / (1 - thB)
okC = U(thB) < 1 and U(rmin) <= L(r) and (cap is None or U(r) < L(cap))
pr('[contraction] need eta <= (1 - theta_B) r: r_min = eta/(1-theta_B) = %s <= r = %s : %s' % (nf(rmin, 8), mp.nstr(L(r), 8), okC))

# ------------------------------------------------------------------ (4) invariance of K_M
A1c = 1 + be + sig * ka
Nc2 = A1c * rho ** 2 + be * rho ** 4 - 2 * rho ** 2 * iv.mpf(L(minc))
def S2_tz(MM, dd, ell):
    bMM = b * MM; eg = bk * dd
    return q * Nc2 * MM + oq * rho ** 2 * (be * (bhi + PhiDhi + 2 * ell / xlo ** 2) * MM
                                          + cabs ** 2 * V12(1, 0, 1, 0, ell) + 2 * cabs * V12(1, 0, eg, bMM, ell)
                                          + V12(eg, bMM, eg, bMM, ell))
def S2_an(MM, dd):
    bMM = b * MM; eg = bk * dd
    Ta = N1ref + dd * TV1seg
    return q * Nc2 * MM + oq * rho ** 2 * (be * Ta * MM + ka * (cabs ** 2 * e1(1, 0, dd) + 2 * cabs * e1(eg, bMM, dd)
                                                               + TV1gt * eg))
s2tz = S2_tz(M, dl, ell1); s2an = S2_an(M, dl)
okI = U(s2tz) <= L(M) and U(s2an) <= L(M) and U(Mhat) <= L(M)
C0an = oq * rho ** 2 * ka * cabs ** 2 * e1(1, 0)
pr('[invariance] Nc2 = sup ||Pi_c\'\'||/||P\'\'|| <= %s ; anchored constant term (1-q) rho^2 kappa c^2 e1(1,0) = %s'
   % (nf(Nc2, 8), nf(C0an)))
pr('  sup_{P in B} ||S(P)\'\'|| <= max(through-zero %s, anchored %s) vs M = %s ; ||Pihat\'\'|| = %s <= M : %s'
   % (nf(s2tz), nf(s2an), mp.nstr(L(M), 6), nf(Mhat), okI))
pr('  equivalently ||S(P)\'\'|| <= theta_M M + C_0 with theta_M (tz) = %s, theta_M (an) = %s'
   % (nf(s2tz / M), nf((s2an - C0an) / M)))
# smallest invariant M for these delta (fixed engine envelopes are monotone upper bounds for smaller M)
lo_, hi_ = mp.mpf(0), mp.mpf(L(M))
for _ in (range(60) if okI else ()):
    mid = (lo_ + hi_) / 2; MM = iv.mpf(mid)
    ellm = Bhi * Lam1 * (bk * rho ** 2 * CW * MM) / ((1 + g) * cm)
    if U(S2_tz(MM, dl, ellm)) <= mid and U(S2_an(MM, dl)) <= mid:
        hi_ = mid
    else:
        lo_ = mid
pr('  smallest M (bisection, same engine envelopes) with S(B_M) in K_M: M_min %s' % ('<= ' + mp.nstr(hi_, 6) if okI else 'n/a (invariance fails at M)'))

# ------------------------------------------------------------------ (5) theta2, C21, X2 inverse
th2 = iv.mpf(U(q * Nc2 + oq * be * rho ** 2 * iv.mpf(max(U(Tan), U(Ttz)))))
A2 = cabs + eps_g
assert U(M) <= L(A2 / a)                         # so that G_h t and G_{P'}/t lie in t*Env(a,b), t^2 = A2/a
C21an = oq * rho ** 2 * (ka * (A2 / a) * TV2s * A2 + 2 * be * TV1gp + be * M * TV1s)
cw = (thB - th2) / C21an
XOK = U(thB) < 1 and U(th2) < 1 and L(cw) > 0
KX = 1 / (1 - thB) if XOK else None
K9 = lambda mu: iv.mpf([0, max(U(KX * (1 + mu * C21an / (1 - th2))), U(1 / (1 - th2)))])
pr('[X2] theta2 = q Nc2 + (1-q) beta rho^2 max(T_an, T_tz) <= %s   [Certified, all priors]' % nf(th2, 8))
pr('  C21 (anchored priors) <= %s = (1-q) rho^2 [kappa (A2/a) TV2 A2 = %s, 2 beta TV1(G_P\') = %s, beta M TV1 = %s]'
   % (nf(C21an, 6), nf(oq * rho ** 2 * ka * (A2 / a) * TV2s * A2, 6), nf(oq * rho ** 2 * 2 * be * TV1gp, 6), nf(oq * rho ** 2 * be * M * TV1s, 6)))
if XOK:
    pr('  weighted norm max(||h\'||, c||h\'\'||) with c = (theta_B - theta2)/C21 = %s: ||D(P)||_X2 <= theta_B = %s,'
       ' ||(I - D(P))^{-1}||_X2 <= %s on the anchored-prior part [through-zero C21 open]' % (mp.nstr(L(cw), 6), nf(thB, 8), nf(KX, 8)))
    pr('  Lemma 9 form (norm ||h\'|| + mu ||h\'\'||): mu = 1e-3 -> %s ; mu = 1e-4 -> %s' % (nf(K9(iv.mpf('1e-3')), 6), nf(K9(iv.mpf('1e-4')), 6)))
else:
    pr('  X2 inverse: not available (theta_B or theta2 >= 1)')

# ------------------------------------------------------------------ (6) defect in X2
ellh = Bhi * Lam1 * (bk * rho ** 2 * CW * Mhat) / ((1 + g) * cm)
s2hat = iv.mpf(max(U(S2_tz(Mhat, eps0, ellh)), U(S2_an(Mhat, eps0))))
pr('[defect X2] ||S(Pihat)\'\'|| <= %s ; ||delta\'\'|| <= ||S(Pihat)\'\'|| + ||Pihat\'\'|| <= %s ; ||delta\'|| <= %s'
   % (nf(s2hat), nf(s2hat + Mhat), nf(eta)))

# ------------------------------------------------------------------ verdict
ok = okC and okI and U(thB) < 1 and U(th2) < 1
pr('[verdict] theta_B < 1: %s ; contraction radius: %s ; K_M invariance: %s  ->  %s'
   % (U(thB) < 1, okC, okI, 'PASS' if ok else 'FAIL'))
if ok:
    pr('  => S has a unique fixed point Pi* in B = {||P - Pihat||_X <= %s, ||P\'\'|| <= %s}; ||Pi* - Pihat||_X <= %s ;'
       ' Pi* in W^{2,infty} with ||Pi*\'\'|| <= %s   [Certified; BOUND4 Section 8 lemmas in LEMMAS.md, S4 and S5 in CLOSE45.md]'
       % (mp.nstr(L(r), 6), mp.nstr(L(M), 6), nf(rmin, 6), mp.nstr(hi_, 6)))
else:
    pr('  => no conclusion: the bootstrap test fails at these (delta, M)')
pr('total %.1fs' % (time.time() - t0))
open(OUT, 'w').write('\n'.join(LOG) + '\n')
