"""c21_tz <f>: C21 at through-zero priors and the X2 inverse bound on ALL priors (C21.md), outward-rounded mpmath.iv.

What is computed (scaled units, calibration B = (0.8,0.5,1), n = 5, q = q_N(f)):
  (0) the switch prior p_s and the edge distance 1 - |m0| on the through-zero set;
  (1) the base-point constants: M2 = ||Pihat''||, M3 = ||Pihat'''|| exactly from the rational C^2 cubic spline;
      |Dl'| <= L1 = (beta/kappa) rho^2 C_W M2 (Lemma W), |Dl''| <= L2 = (beta/kappa) max(C3 rho^2 M2, (4/7) rho^3 M3)
      (Lemma W3, c21_w3.out), on the class B3 = {P in B : ||P''|| <= M2, ||P'''|| <= M3}, which contains Pihat;
  (2) Lemma TZ3 (C21.md section 3): bounds ell1 (lambda'), ell2 (lambda''), m (mu), m' (mu'), m_ij (mu_ij bounded),
      D2 (second variation, = TZ2 with TZ1') and D3 (third variation of V on through-zero paths);
  (3) the through-zero row of (D h)'': theta2_tz ||h''|| + C21_tz ||h'||;
  (4) the anchored row: theta2_an, C21_an (BOUND4.md section 5 formula; f = 0.4 from l4_b4_anch/l5_sliver json,
      f = 0.6 from f9_anch_0.6.json cell by cell, TV1 of the G_P' slot by envelope inclusion);
  (5) theta_X = theta_B (l5_b4_x2_0.4.out / f9_x2_0.6.out), the weighted norm max(||h'||, c||h''||), the X2
      inverse bound on all priors, Lemma 9 forms, the X2 defect and the Newton-Kantorovich requirement in X2;
  (6) robustness: the same rows for larger M2, M3.
Inputs are certified upstream (printed decimals rounded outward by one unit of the last digit).  Writes c21_tz_<f>.out.
Run without python -I (imports neighbours).
"""
import os, sys, re, json, time
import mpmath as mp
from mpmath import iv
from fractions import Fraction as Fr
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
iv.dps = 40
f = sys.argv[1] if len(sys.argv) > 1 else '0.4'
OUT = os.path.join(HERE, 'c21_tz_%s.out' % f)
LOG = []
def pr(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); LOG.append(s)
def X(q):
    q = Fr(q); return iv.mpf(q.numerator) / q.denominator
def _parse(s):
    s = s.strip(); m = re.match(r'^([0-9.]+)(e[-+]?\d+)?$', s)
    mant, ex = m.group(1), m.group(2) or 'e0'
    nd = len(mant.split('.')[1]) if '.' in mant else 0
    return iv.mpf(mant + ex), iv.mpf('1e%d' % (int(ex[1:]) - nd))
def up_str(s):
    v, u = _parse(s); return v + u
def dn_str(s):
    v, u = _parse(s); return v - u
def U(x): return mp.mpf(x.b)
def L(x): return mp.mpf(x.a)
def Uiv(x): return iv.mpf(U(x))
def nf(x, d=6): return mp.nstr(U(x), d)
def imax(*xs): return iv.mpf(max(U(x) for x in xs))

t0 = time.time()
import f9_common as F9
if f == '0.4':
    Mo = F9.model(f)
else:
    Mo, _psi = F9.register(f)
from l4_b2_core import Calib, BETA, KAPPA, SIGMA, RHO, S_, PBAR
from l4_b3_core import Ball
C = Calib(f)
q = X(C.q); oq = 1 - q; be = X(BETA); ka = X(KAPPA); rho = X(RHO); s_ = X(S_); sig = X(SIGMA)
psi = X(C.psi); DL = X(C.Dfr); cL = 1 - DL
bk = be / ka; a = bk * X(PBAR); b = bk * s_ * rho; cabs = bk * psi
assert Fr(Mo.psi) == Fr(C.psi) or f != '0.4'

# ------------------------------------------------------------------ upstream: BOUND2 at Pi_L, C_W, C3
b2 = open(os.path.join(HERE, ('l4_b2_cert_%s.out' if f == '0.4' else 'f9_b2_cert_%s.out') % f)).read()
if f != '0.4':
    assert ('psi_hat = %s' % C.psi) in b2
Rint = re.search(r'R = \[([0-9.e-]+), ([0-9.e-]+)\]', b2)
R_hi = iv.mpf(Rint.group(2)) + iv.mpf('1e-15')
negm = up_str(re.search(r'max negmass ([0-9.e-]+)', b2).group(1))
minc = dn_str(re.search(r'inf_p int min\(A_c, B_c\) >= ([0-9.e-]+)', b2).group(1))
N1ref = R_hi + 2 * negm
Nc2 = (1 + be + sig * ka) * rho ** 2 + be * rho ** 4 - 2 * rho ** 2 * iv.mpf(L(minc))
CW = up_str(re.search(r'C_W <= ([0-9.e-]+)', open(os.path.join(HERE, 'b4_cw.out')).read()).group(1))
w3 = open(os.path.join(HERE, 'c21_w3.out')).read()
C3 = up_str(re.search(r'C3_int <= ([0-9.e-]+)', w3).group(1))

# ------------------------------------------------------------------ the set B, theta_X, and the through-zero radius
if f == '0.4':
    J = json.load(open(os.path.join(HERE, 'l4_b4_anch_0.4.json')))
    dtzfr = Fr(J['delta']); Mfr = Fr(J['M'])
    x2 = open(os.path.join(HERE, 'l5_b4_x2_0.4.out')).read()
    thX = up_str(re.search(r'theta_B = sup_\{P in B\} \|\|D\(P\)\|\|_X <= ([0-9.e-]+)', x2).group(1))
    dd2 = up_str(re.search(r"\|\|delta''\|\| <= \|\|S\(Pihat\)''\|\| \+ \|\|Pihat''\|\| <= ([0-9.e-]+)", x2).group(1))
    eta = up_str(re.search(r"\|\|delta'\|\| <= ([0-9.e-]+)\s*$", x2.split('[defect X2]')[1].split('\n')[0]).group(1))
    rB = '2.72008e-6 (slope radius about Pihat), M = 1/500'
else:
    J = json.load(open(os.path.join(HERE, 'f9_anch_%s.json' % f)))
    assert J['ok'] and Fr(J['psi']) == C.psi and Fr(J['q']) == C.q
    dtzfr = Fr(J['dtz']); Mfr = Fr(J['M'])
    x2 = open(os.path.join(HERE, 'f9_x2_%s.out' % f)).read()
    thX = up_str(re.search(r'theta_B = sup_\{P in B\} \|\|D\(P\)\|\|_X <= ([0-9.e-]+)', x2).group(1))
    eta = up_str(re.search(r"eta = \|\|delta'\|\| <= ([0-9.e-]+)", x2).group(1))
    mi = re.search(r"sup \|\|S\(P\)''\|\| <= max\(through-zero ([0-9.e-]+), anchored ([0-9.e-]+)\)", x2)
    dd2 = None   # set below, crude: ||delta''|| <= sup_B ||S(P)''|| + ||Pihat''|| (Pihat in B)
    SPpp = imax(up_str(mi.group(1)), up_str(mi.group(2)))
    rB = '%s (slope radius about Pihat), M = %s' % (J['r'], J['M'])
Mball = X(Mfr); dtz = X(dtzfr); eg_tz = bk * dtz
pr('c21_tz f=%s: q=%s psi_hat=%s D_L=%s ; B: r = %s ; theta_X = sup_B ||D(P)||_X <= %s'
   % (f, C.q, C.psi, nf(DL, 12), rB, nf(thX, 8)))

# ------------------------------------------------------------------ (0) switch prior and edge distance
k = X(C.kfr)
ps_L = 1 / k
pr('[switch] m0 = k p on Pi_L, k = (D_L - s)/(s(1 - D_L)) = %s ; through-zero <=> |m0| <= 1 <=> |p| <= p_s = 1/k = %s scaled (%s paper)'
   % (nf(k, 8), nf(ps_L, 8), nf(2 * ps_L, 8)))
dA = a * dtz / cL
pr('  for P in the ball (anchor-value shift |A0_P - c_L d0| <= a delta): p_s(P) in [%s, %s] scaled ; on the through-zero'
   ' set 1 - |m0| takes every value in (0, 1]: inf edge distance = 0 (attained in the limit p -> p_s)'
   % (mp.nstr(L((1 - dA) / k), 8), nf((1 + dA) / k, 8)))

# ------------------------------------------------------------------ (1) base point constants
cc = [c + [Fr(0)] * (4 - len(c)) for c in Mo.Pi.c]
hs = Mo.Pi.hs
jump = max(abs((2 * cc[i][2] + 6 * cc[i][3] * hs) - 2 * cc[i + 1][2]) for i in range(len(cc) - 1))
assert jump == 0                                   # Pihat'' continuous: C^2 cubic spline, Pihat''' piecewise constant
M2p = max(max(abs(2 * c[2]), abs(2 * c[2] + 6 * c[3] * hs)) for c in cc)
M3p = max(abs(6 * c[3]) for c in cc)
M2hat = X(2 * M2p); M3hat = X(4 * M3p)             # scaled = 2 x (Pi''), 4 x (Pi''') paper
if f != '0.4':
    dd2 = SPpp + M2hat
pr('[base point] Pihat is a C^2 cubic spline (exact: jumps of Pihat\'\' at the %d interior knots = %s):'
   ' M2 = ||Pihat\'\'|| = %s, M3 = ||Pihat\'\'\'|| = %s (scaled)' % (len(cc) - 1, jump, nf(M2hat, 8), nf(M3hat, 8)))
pr('  C_W <= %s (b4_cw), C3_int <= %s (c21_w3), edge constants 2/3 and 4/7' % (nf(CW, 10), nf(C3, 10)))

# ------------------------------------------------------------------ (2) band and Lemma TZ3 constants
Btz = Ball(f, dtzfr)
Dm = X(Btz.Dmfr); Dp = X(Btz.Dpfr); cm = 1 - Dp; cp = 1 - Dm
def lamstar(D):
    sq = iv.sqrt(1 + 4 * D - 4 * D * D)
    return ((1 - 2 * D) + sq) / (4 * (1 - D))
llo = iv.mpf(L(lamstar(Dm))); lhi = iv.mpf(U(lamstar(Dp)))
xlo = 2 * llo - 1; xhi = 2 * lhi - 1; xband = iv.mpf([L(xlo), U(xhi)])
assert L(xlo) > 0
Blo = 1 + Dm * (1 / xhi ** 2 - 1); Bhi = 1 + Dp * (1 / xlo ** 2 - 1)
g = Blo / cp; gp_ = Dm / (xhi ** 2 * cp)
PhiDhi = llo + (1 - llo) / xlo; bhi = (1 - llo) / xlo
Lam1 = Uiv(PhiDhi / Blo)
PlD = 1 / xlo ** 2 - 1                              # |Phi_lambda D| = x^-2 - 1
Pll = 4 * Dp / xlo ** 3                             # |Phi_lambda lambda|
K3x = Uiv(imax(abs(3 - 2 / xband)))                 # |2 Phi_lambda D + 1| = |3 - 2/x^2|
assert U(g) > 1 and U(gp_) > 1
pr('[band] delta_tz = %s: Dl in [%s, %s], x in [%s, %s], B_lo = %s, g = %s, g\' = %s, Phi_D <= %s'
   % (mp.nstr(U(dtz), 6), mp.nstr(L(Dm), 10), nf(Dp, 10), mp.nstr(L(xlo), 10), nf(xhi, 10), mp.nstr(L(Blo), 8),
      mp.nstr(L(g), 8), mp.nstr(L(gp_), 8), nf(PhiDhi, 10)))

class TZ3:
    """Lemma TZ3 constants for |Dl'| <= L1, |Dl''| <= L2."""
    def __init__(s, L1, L2):
        s.L1, s.L2 = L1, L2
        ellA = Bhi * Lam1 * L1 / ((1 + g) * cm)            # TZ1'(b) with Lambda1 <= Phi_D,hi/B_lo
        ellB = PhiDhi * L1 / (Blo + cm)                    # TZ3(a): bounded solution of (Z1)
        s.ell1 = imax(iv.mpf(0), iv.mpf(min(U(ellA), U(ellB))))
        s.ell2 = (Pll * s.ell1 ** 2 + K3x * L1 * s.ell1 + PhiDhi * L2) / (Blo + 2 * cm)
        s.Ttz = bhi + PhiDhi + s.ell1 / (xlo ** 2 * (gp_ + 1))
    def m(s, E):
        A, B = E[0], E[1]
        return (PhiDhi * B + s.ell1 * A) / Blo
    def mp_(s, E):
        A, B, Cc = E
        return ((Pll * s.ell1 + PlD * s.L1) * s.m(E) + (PlD * s.ell1 + s.ell1) * B + PhiDhi * Cc + s.ell2 * A) / (Blo + cm)
    def mij(s, Ei, Ej):
        mi, mj = s.m(Ei), s.m(Ej)
        return (Pll * mi * mj + PlD * (mi * Ej[1] + mj * Ei[1]) + Ei[0] * s.mp_(Ej) + Ej[0] * s.mp_(Ei)) / Blo
    def D2(s, Ei, Ej):
        mi, mj = s.m(Ei), s.m(Ej)
        sr = (mi * Ej[1] + mj * Ei[1]) / xlo ** 2 + 4 * Dp * mi * mj / xlo ** 3
        ss = Dp * (mi * Ej[0] + mj * Ei[0]) / (xlo ** 2 * cm)
        return ss / gp_ + sr / (gp_ + 1)
    def D3(s, Ei, Ej, Ek):
        mi, mj, mk = s.m(Ei), s.m(Ej), s.m(Ek)
        mij, mik, mjk = s.mij(Ei, Ej), s.mij(Ei, Ek), s.mij(Ej, Ek)
        Ai, Aj, Ak = Ei[0], Ej[0], Ek[0]; Bi, Bj, Bk = Ei[1], Ej[1], Ek[1]
        ss = Dp / (xlo ** 2 * cm) * (mij * Ak + mik * Aj + mjk * Ai)
        sr = (4 / xlo ** 3 * (Bi * mj * mk + Bj * mi * mk + Bk * mi * mj) + (Bi * mjk + Bj * mik + Bk * mij) / xlo ** 2
              + 24 * Dp / xlo ** 4 * mi * mj * mk + 4 * Dp / xlo ** 3 * (mik * mj + mjk * mi + mij * mk))
        return ss / gp_ + sr / (gp_ + 1)

Z0 = iv.mpf(0)
cWp = bk * rho ** 2 * CW                             # |G_h''| <= cWp ||h''||  (Lemma W)
def rows_tz(M2, M3, verbose=False):
    L1 = bk * rho ** 2 * CW * M2
    L2 = bk * imax(C3 * rho ** 2 * M2, iv.mpf(4) / 7 * rho ** 3 * M3)
    T = TZ3(L1, L2)
    A2 = cabs + eg_tz
    EP1 = (A2, b * M2, cWp * M3)                     # G_{P'}: |.| <= |c| + eps_g, |.'| <= b M2, |.''| <= (beta/kappa) rho^2 C_W M3
    EP2 = (bk * M2, b * M3, Z0)                      # G_{P''}
    Eh_1 = (a, b, Z0); Eh_2 = (Z0, Z0, cWp)          # G_h per ||h'|| and per ||h''||
    Ehp_1 = (bk, Z0, Z0); Ehp_2 = (Z0, b, Z0)        # G_{h'} per ||h'|| and per ||h''||
    d3_1 = T.D3(Eh_1, EP1, EP1); d3_2 = T.D3(Eh_2, EP1, EP1)
    d2a_1 = T.D2(Ehp_1, EP1); d2a_2 = T.D2(Ehp_2, EP1)
    d2b_1 = T.D2(Eh_1, EP2)
    th2 = q * Nc2 + oq * (be * rho ** 2 * T.Ttz + ka * rho ** 2 * (d3_2 + 2 * d2a_2))
    c21 = oq * ka * rho ** 2 * (d3_1 + 2 * d2a_1 + d2b_1)
    if verbose:
        pr('[TZ3] L1 = |Dl\'| <= %s ; L2 = |Dl\'\'| <= %s ; ell1 = |lambda\'| <= %s ; ell2 = |lambda\'\'| <= %s ; T_tz (TZ1\') = %s'
           % (nf(L1), nf(L2), nf(T.ell1), nf(T.ell2), nf(T.Ttz, 8)))
        pr('  G_h : m = %s, m\' = %s (per ||h\'||) ; m\' = %s (per ||h\'\'||) ; G_P\': m = %s, m\' = %s ; mu_hP\' (bounded) <= %s + %s ||h\'\'||'
           % (nf(T.m(Eh_1)), nf(T.mp_(Eh_1)), nf(T.mp_(Eh_2)), nf(T.m(EP1)), nf(T.mp_(EP1)), nf(T.mij(Eh_1, EP1)), nf(T.mij(Eh_2, EP1))))
        pr('  |D^3V[G_h,G_P\',G_P\']| <= %s ||h\'|| + %s ||h\'\'|| ; |D^2V[G_h\',G_P\']| <= %s ||h\'|| + %s ||h\'\'|| ;'
           ' |D^2V[G_h,G_P\'\']| <= %s ||h\'||' % (nf(d3_1), nf(d3_2), nf(d2a_1), nf(d2a_2), nf(d2b_1)))
        pr('  through-zero row: (1-q) kappa rho^2 [D3 = %s, 2 D2(h\',P\') = %s, D2(h,P\'\') = %s] -> C21_tz <= %s ;'
           ' theta2_tz = q Nc2 %s + (1-q)[beta rho^2 T_tz %s + kappa rho^2 (D3 %s + 2 D2 %s)] <= %s'
           % (nf(oq * ka * rho ** 2 * d3_1), nf(oq * ka * rho ** 2 * 2 * d2a_1), nf(oq * ka * rho ** 2 * d2b_1), nf(c21, 8),
              nf(q * Nc2), nf(oq * be * rho ** 2 * T.Ttz), nf(oq * ka * rho ** 2 * d3_2), nf(oq * ka * rho ** 2 * 2 * d2a_2), nf(th2, 8)))
    return th2, c21, T

th2_tz, C21_tz, Thz = rows_tz(M2hat, M3hat, verbose=True)

# ------------------------------------------------------------------ (4) anchored rows
if f == '0.4':
    sup = J['sup']
    JS = json.load(open(os.path.join(HERE, 'l5_sliver_0.4.json')))
    assert JS['ok'] and JS['b4']['delta'] == J['delta'] and JS['b4']['M'] == J['M']
    for kk in sup:
        for qq in ('TV0', 'TV1', 'TV2'):
            sup[kk][qq] = max(sup[kk][qq], JS['b4']['sup'][kk][qq])
    dl = X(Fr(J['delta'])); epsg = bk * dl; A2 = cabs + epsg
    Tan = N1ref + dl * iv.mpf(sup['seg']['TV1'])
    assert J['env']['gp'][0] >= float(U(A2)) * (1 - 1e-12) and J['env']['gp'][1] >= float(U(b * Mball)) * (1 - 1e-12)
    assert U(Mball) <= L(A2 / a)
    C21an = oq * rho ** 2 * (ka * (A2 / a) * iv.mpf(sup['std']['TV2']) * A2 + 2 * be * iv.mpf(sup['gp']['TV1'])
                             + be * Mball * iv.mpf(sup['std']['TV1']))
    th2an = q * Nc2 + oq * be * rho ** 2 * Tan
    pr('[anchored] (BOUND4 section 5; sups over A0 in (0, A0max] incl. sliver) T_an <= %s ; C21_an <= %s ; theta2_an <= %s'
       % (nf(Tan, 8), nf(C21an, 8), nf(th2an, 8)))
else:
    cells = J['cells']; dG = X(Fr(J['dG'])); aG = U(a * dG)
    def nbr(i):
        c = cells[i]; lo = c['A0a'] - 2 * float(aG) * (1 + 1e-12); hi = c['A0b'] + 2 * float(aG) * (1 + 1e-12)
        return [j for j, d in enumerate(cells) if d['A0b'] >= lo and d['A0a'] <= hi]
    C21an = iv.mpf(0); th2an = iv.mpf(0); worst = None; TanM = iv.mpf(0)
    for i, c in enumerate(cells):
        dl = X(Fr(c['delta'])); epsg = bk * dl; A2c = cabs + epsg
        assert c['eps_g'] >= float(U(epsg)) * (1 - 1e-12) and c['bM'] >= float(U(b * Mball)) * (1 - 1e-12)
        TV1N = iv.mpf(max(cells[j]['res']['std']['TV1'] for j in nbr(i)))
        Tan = iv.mpf(min(U(N1ref + dl * TV1N), U(iv.mpf(c['res']['std']['TV0']))))
        TV1c = iv.mpf(c['res']['std']['TV1']); TV2c = iv.mpf(c['res']['std']['TV2'])
        tinc = imax(A2c / a, (b * Mball) / b)          # env(A2c, bM) inside tinc * env(a, b)
        TV1gp = tinc * TV1c
        assert U(Mball) <= L(A2c / a)
        cr = oq * rho ** 2 * (ka * (A2c / a) * TV2c * A2c + 2 * be * TV1gp + be * Mball * TV1c)
        if U(cr) > U(C21an):
            C21an = Uiv(cr); worst = (c['A0a'], c['A0b'], cr, oq * rho ** 2 * ka * (A2c / a) * TV2c * A2c, oq * rho ** 2 * 2 * be * TV1gp, oq * rho ** 2 * be * Mball * TV1c)
        TanM = imax(TanM, Tan)
    th2an = q * Nc2 + oq * be * rho ** 2 * TanM
    pr('[anchored] %d cells (LOC radii, F95.md); worst C21 cell [%.3e, %.3e]: (1-q) rho^2 [kappa (A2/a) TV2 A2 = %s,'
       ' 2 beta TV1(A2,bM) = %s (envelope inclusion), beta M TV1 = %s] -> C21_an <= %s ; max T_an <= %s ; theta2_an <= %s'
       % (len(cells), worst[0], worst[1], nf(worst[3]), nf(worst[4]), nf(worst[5]), nf(C21an, 8), nf(TanM, 8), nf(th2an, 8)))
    th2_f9 = up_str(re.search(r'theta2 = q Nc2 \+ \(1-q\) beta rho\^2 max\(T_an, T_tz\) <= ([0-9.e-]+)', x2).group(1))
    assert U(th2an) <= U(th2_f9) + mp.mpf('1e-12')

# ------------------------------------------------------------------ (5) assembly
th2 = imax(th2an, th2_tz); C21 = imax(C21an, C21_tz)
pr('[X2] all priors: ||(D h)\'\'|| <= theta2 ||h\'\'|| + C21 ||h\'|| with theta2 = max(an %s, tz %s) <= %s, C21 = max(an %s, tz %s) <= %s'
   % (nf(th2an, 8), nf(th2_tz, 8), nf(th2, 8), nf(C21an, 8), nf(C21_tz, 8), nf(C21, 8)))
ok = U(thX) < 1 and U(th2) < 1
if U(th2) < L(thX):
    cw = iv.mpf(L((thX - th2) / C21)); thX2 = thX
else:
    cw = iv.mpf(L((1 - th2) / (2 * C21))); thX2 = imax(thX, th2 + cw * C21)
KX2 = 1 / (1 - thX2); KX = 1 / (1 - thX)
K9 = lambda mu: imax(KX * (1 + mu * C21 / (1 - th2)), 1 / (1 - th2))
pr('  weighted norm |h|_c = max(||h\'||, c ||h\'\'||), c = %s: ||D(P)||_X2 <= %s, ||(I - D(P))^{-1}||_X2 <= %s  [all priors; %s]'
   % (mp.nstr(L(cw), 6), nf(thX2, 8), nf(KX2, 8), 'PASS' if ok else 'FAIL'))
pr('  Lemma 9 form (norm ||h\'|| + mu ||h\'\'||): mu = 1e-3 -> %s ; mu = 1e-4 -> %s ; mu = 1e-5 -> %s'
   % (nf(K9(iv.mpf('1e-3')), 6), nf(K9(iv.mpf('1e-4')), 6), nf(K9(iv.mpf('1e-5')), 6)))
if dd2 is not None:
    eta2 = imax(eta, cw * dd2)
    pr('[NK in X2] (||delta\'\'|| <= %s: f=0.4 from l5_b4_x2, else crude sup_B ||S(P)\'\'|| + ||Pihat\'\'||) defect |S(Pihat) - Pihat|_c <= max(eta %s, c ||delta\'\'|| %s) = %s ; Newton-Kantorovich in X2 would'
       ' close with any Lipschitz constant L_X2 of D on an X2-ball with 2 K^2 |delta|_c L_X2 <= 1, i.e. L_X2 <= %s (L_X2 open)'
       % (nf(dd2), nf(eta), nf(cw * dd2), nf(eta2), nf(1 / (2 * KX2 ** 2 * eta2), 6)))
else:
    pr('[NK in X2] defect in X2 not computed at this f (f9_x2 does not print ||delta\'\'||); slope defect eta <= %s' % nf(eta))

# ------------------------------------------------------------------ (6) robustness in (M2, M3)
pr('[robustness] through-zero row on B3(M2, M3) = {P in B : ||P\'\'|| <= M2, ||P\'\'\'|| <= M3}:')
for (m2, m3, tag) in ((M2hat, M3hat, 'Pihat'), (M2hat, 10 * M3hat, 'M3 x10'), (M2hat, 100 * M3hat, 'M3 x100'),
                      (Mball, M3hat, 'M2 = M of B'), (Mball, 100 * M3hat, 'M2 = M, M3 x100'), (Mball, iv.mpf(1), 'M2 = M, M3 = 1')):
    t2_, c2_, T_ = rows_tz(m2, m3)
    cr_ = iv.mpf(L((thX - imax(th2an, t2_)) / imax(C21an, c2_)))
    pr('  %-16s M2 = %s, M3 = %s: L2 = %s, theta2_tz <= %s, C21_tz <= %s ; all priors: c = %s, ||(I-D)^-1||_X2 <= %s'
       % (tag, nf(m2), nf(m3), nf(T_.L2), nf(t2_, 6), nf(c2_, 6), mp.nstr(L(cr_), 6), nf(KX, 8)))
for m2, tag in ((M2hat, "M2 = ||Pihat''||"), (Mball, 'M2 = M of B')):
    lo_, hi_ = mp.mpf(0), mp.mpf(10)
    for _ in range(80):
        mid = (lo_ + hi_) / 2
        if U(rows_tz(m2, iv.mpf(mid))[0]) < L(thX): lo_ = mid
        else: hi_ = mid
    c2cap = rows_tz(m2, iv.mpf(lo_))[1]
    pr('  largest M3 with theta2_tz < theta_X at %s: M3 >= %s (scan cap 10; = %s x ||Pihat\'\'\'||), where C21_tz <= %s'
       % (tag, mp.nstr(lo_, 6), mp.nstr(lo_ / U(M3hat), 6), nf(c2cap, 6)))
pr('[verdict] theta_X < 1: %s ; theta2 < 1: %s ; C21 finite on all priors ->  %s' % (U(thX) < 1, U(th2) < 1, 'PASS' if ok else 'FAIL'))
pr('total %.1fs' % (time.time() - t0))
open(OUT, 'w').write('\n'.join(LOG) + '\n')
