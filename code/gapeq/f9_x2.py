"""f9_x2 <f>: the W^{2,infty} bootstrap of BOUND4.md (assembly of l5_b4_x2.py) with three changes (F95.md):
  (LOC)  prior-local ball radii: every per-prior bound uses delta(p) = E0(Y(p)) + r (f9_anch.py) instead of the
         global delta = eps0 + r; anchored rows are assembled cell by cell (A0 cells of f9_anch_<f>.json), a cell
         using the sups of its neighbours within 2 a dG for the mean-value steps of REF/AN;
  (TZ1') sharpened through-zero constants: Lambda1 <= Phi_D,hi / B_lo (exact identity lambda*' = Phi_D/(-Phi_lambda)
         in place of an interval evaluation of the closed form, which overestimates by 80x at f = 0.95);
         int E <= E|z - m0| /(g'+1) <= 1/(g'+1) (propagator integrated, E|z - m0| <= 1) in T_tz;
         |mu| <= sup|S| / B_lo; int |z - m0| f_z <= 1 in V12;
  (REF)  |H_delta| <= a delta (LEMMAS.md Lemma REF), with the mix2 envelope (1, b/a).
Inputs: f9_b2_cert_<f>.out (BOUND2 at Pi_L = psi_hat p), f9_b1_run_<f>.out (eta, slope range), f9_anch_<f>.json,
b4_cw.out (C_W), the exact spline (||Pihat''||, E0).  Outward-rounded mpmath.iv throughout.  Writes f9_x2_<f>.out.
"""
import os, sys, re, json, time
import mpmath as mp
from mpmath import iv
from fractions import Fraction as Fr
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
iv.dps = 40
f = sys.argv[1] if len(sys.argv) > 1 else '0.7'
B1TAG = sys.argv[2] if len(sys.argv) > 2 else ''     # b1_run variant (finer grids), see f9_wrap.py
OUT = os.path.join(HERE, 'f9_x2_%s%s.out' % (f, B1TAG))
LOG = []
def pr(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); LOG.append(s)
def X(q):
    q = Fr(q); return iv.mpf(q.numerator) / q.denominator
def up_str(s):
    s = s.strip(); m = re.match(r'^([0-9.]+)(e[-+]?\d+)?$', s)
    mant, ex = m.group(1), m.group(2) or 'e0'
    nd = len(mant.split('.')[1]) if '.' in mant else 0
    return iv.mpf(mant + ex) + iv.mpf('1e%d' % (int(ex[1:]) - nd))
def dn_str(s):
    s = s.strip(); m = re.match(r'^([0-9.]+)(e[-+]?\d+)?$', s)
    mant, ex = m.group(1), m.group(2) or 'e0'
    nd = len(mant.split('.')[1]) if '.' in mant else 0
    return iv.mpf(mant + ex) - iv.mpf('1e%d' % (int(ex[1:]) - nd))
def U(x): return mp.mpf(x.b)
def L(x): return mp.mpf(x.a)
def nf(x, d=6): return mp.nstr(U(x), d)
def Uiv(x): return iv.mpf(U(x))      # upper end as a point interval

t0 = time.time()
import f9_common as F
Mo, psi = F.register(f)
from l4_b2_core import Calib, BETA, KAPPA, SIGMA, RHO, S_, PBAR
from l4_b3_core import Ball
C = Calib(f)
J = json.load(open(os.path.join(HERE, 'f9_anch_%s.json' % f)))
assert J['ok'] and Fr(J['psi']) == psi == C.psi and Fr(J['q']) == C.q
r = X(Fr(J['r'])); Mfr = Fr(J['M']); M = X(Mfr)
q = X(C.q); oq = 1 - q; be = X(BETA); ka = X(KAPPA); rho = X(RHO); s_ = X(S_); sig = X(SIGMA)
DL = X(C.Dfr); cL = 1 - DL; bk = be / ka
a = bk * X(PBAR); b = bk * s_ * rho; cabs = bk * X(psi); bM = b * M
pr('f9_x2 f=%s: q=%s psi_hat=%s (window-centred, f9_psi) D_L=%s ; r=%s, M=%s (scaled units)' % (f, C.q, psi, nf(DL, 12), J['r'], Mfr))

# ------------------------------------------------------------------ upstream certified numbers
t2 = open(os.path.join(HERE, 'f9_b2_cert_%s.out' % f)).read()
assert ('psi_hat = %s' % psi) in t2, 'f9_b2_cert was not run at this psi_hat'
Rint = re.search(r'R = \[([0-9.e-]+), ([0-9.e-]+)\]', t2)
R_hi = iv.mpf(Rint.group(2)) + iv.mpf('1e-15')
negm = up_str(re.search(r'max negmass ([0-9.e-]+)', t2).group(1))
Bst = up_str(re.search(r'B\* <= ([0-9.e-]+)', t2).group(1))
t1m = up_str(re.search(r'max t1 ([0-9.e-]+)', t2).group(1))
N3 = up_str(re.search(r'max N3 ([0-9.e-]+)', t2).group(1))
Nc = up_str(re.search(r'N_c = sup_p .*?<= ([0-9.e-]+)', t2).group(1))
minc = dn_str(re.search(r'inf_p int min\(A_c, B_c\) >= ([0-9.e-]+)', t2).group(1))
N1ref = R_hi + 2 * negm
N2 = Bst + t1m
t1 = open(os.path.join(HERE, 'f9_b1_run_%s%s.out' % (f, B1TAG))).read()
eta = up_str(re.search(r"SLOPE NORM: \|\|delta'\|\|_inf <= ([0-9.e-]+)", t1).group(1))
sl = re.search(r'Pihat slopes in \[([0-9.e-]+), ([0-9.e-]+)\]', t1)
pmin = dn_str(sl.group(1)); pmax = up_str(sl.group(2))
assert U(pmin) <= L(X(Mo.slope_min)) and U(X(Mo.slope_max)) <= L(pmax)
CW = up_str(re.search(r'C_W <= ([0-9.e-]+)', open(os.path.join(HERE, 'b4_cw.out')).read()).group(1))
PSIS = ka * (1 - s_) / (s_ * be * rho)
capNL = iv.mpf(min(L(PSIS - pmax), L(pmin)))
capG = iv.mpf(L(((1 + sig * ka) * pmin - be * rho * pmax) / (1 + sig * ka + be * rho)))
pr('  BOUND2 (Pi_L): int|k|+c0 <= %s, N2 <= %s, N3 <= %s, N_c <= %s, inf int min(A_c,B_c) >= %s'
   % (nf(N1ref, 10), nf(N2, 8), nf(N3, 6), nf(Nc, 10), mp.nstr(L(minc), 10)))
pr('  BOUND1: eta = ||delta\'|| <= %s ; Pihat slopes in [%s, %s] ; NL cap r < %s, G\'>0 cap r < %s ; C_W <= %s'
   % (nf(eta), mp.nstr(L(pmin), 12), nf(pmax, 12), mp.nstr(L(capNL), 6), mp.nstr(L(capG), 6), nf(CW, 10)))
_cc = [c + [Fr(0)] * (4 - len(c)) for c in Mo.Pi.c]
M2p = max(max(abs(2 * c[2]), abs(2 * c[2] + 6 * c[3] * Mo.Pi.hs)) for c in _cc)
Mhat = X(2 * M2p)
pr('  ||Pihat\'\'||_inf = %s (scaled; exact rational spline)' % nf(Mhat, 8))
# re-derive the local radii exactly (cross-check of f9_anch)
dG = X(Fr(J['dG'])); E0g = F.E0(Mo, psi, Fr(8, 5))
assert Fr(J['dG']) == E0g + Fr(J['r'])
pr('  LOC: E0 global = %s (=: eps0 at this psi_hat); dG = E0 + r = %s ; through-zero delta_tz = %s'
   % (nf(X(E0g)), nf(dG), nf(X(Fr(J['dtz'])))))

# ------------------------------------------------------------------ through-zero (TZ1', TZ2')
dtz = X(Fr(J['dtz']))
Btz = Ball(f, Fr(J['dtz']))
Dm = X(Btz.Dmfr); Dp = X(Btz.Dpfr)
cm = 1 - Dp; cp = 1 - Dm
def lamstar(D):
    sq = iv.sqrt(1 + 4 * D - 4 * D * D)
    return ((1 - 2 * D) + sq) / (4 * (1 - D))
llo = iv.mpf(L(lamstar(Dm))); lhi = iv.mpf(U(lamstar(Dp)))
xlo = 2 * llo - 1; xhi = 2 * lhi - 1
assert L(xlo) > 0
Blo = 1 + Dm * (1 / xhi ** 2 - 1); Bhi = 1 + Dp * (1 / xlo ** 2 - 1)
g = Blo / cp
gp_ = Dm / (xhi ** 2 * cp)
PhiDhi = llo + (1 - llo) / xlo; bhi = (1 - llo) / xlo
Lam1 = Uiv(PhiDhi / Blo)                         # lambda*'(D) = Phi_D/(-Phi_lambda) <= Phi_D,hi / B_lo
LD = bk * rho ** 2 * CW * M
def ellf(MM): return Bhi * Lam1 * (bk * rho ** 2 * CW * MM) / ((1 + g) * cm)
ell1 = ellf(M)
def mfun(A, Bv, ell): return (PhiDhi * Bv + ell * A) / Blo
def V12(A1, B1, A2, B2, ell):
    m1 = mfun(A1, B1, ell); m2 = mfun(A2, B2, ell)
    sr = (m1 * B2 + m2 * B1) / xlo ** 2 + 4 * Dp * m1 * m2 / xlo ** 3
    ss = Dp * (m1 * A2 + m2 * A1) / (xlo ** 2 * cm)
    return ka * (sr / (gp_ + 1) + ss / gp_)
def Ttzf(ell): return bhi + PhiDhi + ell / (xlo ** 2 * (gp_ + 1))
Ttz = Ttzf(ell1)
eg_tz = bk * dtz
pr('[TZ\' constants] delta_tz = %s: Dl in [%s, %s]; lambda in [%s, %s]; x in [%s, %s]'
   % (mp.nstr(U(dtz), 6), mp.nstr(L(Dm), 10), nf(Dp, 10), mp.nstr(L(llo), 10), nf(lhi, 10), mp.nstr(L(xlo), 10), nf(xhi, 10)))
pr('  B_lo = %s; g = %s; g\' = %s; Phi_D <= %s; b <= %s; Lambda1 = sup lambda*\' <= Phi_D/B_lo = %s'
   % (mp.nstr(L(Blo), 8), mp.nstr(L(g), 8), mp.nstr(L(gp_), 8), nf(PhiDhi, 10), nf(bhi, 8), nf(Lam1, 8)))
pr('  L_D = %s ; ell1 = %s ; T_tz = b + Phi_D + ell1/(x^2 (g\'+1)) = %s' % (nf(LD), nf(ell1), nf(Ttz, 8)))
Ntz_parts = (oq * be * rho * Ttz, oq * rho * cabs * V12(a, b, 1, 0, ell1), oq * rho * V12(a, b, eg_tz, bM, ell1))
Ntz = q * Nc + sum(Ntz_parts)
pr('[theta_B] through-zero priors: qN_c = %s + (1-q)[beta rho T_tz = %s, rho|c|V12(a,b;1,0) = %s, rho V12(a,b;g~) = %s] -> %s'
   % (nf(q * Nc), nf(Ntz_parts[0]), nf(Ntz_parts[1]), nf(Ntz_parts[2]), nf(Ntz, 8)))

# ------------------------------------------------------------------ anchored cells (LOC, REF, AN)
cells = J['cells']
aG = U(a * dG)
def nbr(i):
    c = cells[i]; lo = c['A0a'] - 2 * float(aG) * (1 + 1e-12); hi = c['A0b'] + 2 * float(aG) * (1 + 1e-12)
    return [j for j, d in enumerate(cells) if d['A0b'] >= lo and d['A0a'] <= hi]
A1c = 1 + be + sig * ka
Nc2 = A1c * rho ** 2 + be * rho ** 4 - 2 * rho ** 2 * iv.mpf(L(minc))
rows = []
for i, c in enumerate(cells):
    dl = X(Fr(c['delta'])); eg = bk * dl
    assert c['eps_g'] >= float(U(eg)) * (1 - 1e-12) and c['bM'] >= float(U(bM)) * (1 - 1e-12)
    NB = nbr(i)
    TV1N = iv.mpf(max(cells[j]['res']['std']['TV1'] for j in NB))
    TV2N = iv.mpf(max(cells[j]['res']['mix2']['TV2'] for j in NB))
    TV0c = iv.mpf(c['res']['std']['TV0']); TV1c = iv.mpf(c['res']['std']['TV1']); TV1gt = iv.mpf(c['res']['gt']['TV1'])
    Tan = iv.mpf(min(U(N1ref + dl * TV1N), U(TV0c)))
    def e1(A, Bv, dl=dl, TV2N=TV2N): return (A * N3 + Bv * N2) / cL + a * dl * TV2N * A   # bind this cell's values
    parts = (oq * be * rho * Tan, oq * rho * ka * cabs * e1(a, b), oq * rho * ka * TV1c * eg)
    Nan = q * Nc + sum(parts)
    def S2an(MM, Tan=Tan, eg=eg, e1=e1, TV1gt=TV1gt):   # bind this cell's values (called after the loop)
        return q * Nc2 * MM + oq * rho ** 2 * (be * Tan * MM + ka * (cabs ** 2 * e1(1, 0) + 2 * cabs * e1(eg, b * MM) + TV1gt * eg))
    rows.append(dict(i=i, Nan=Nan, parts=parts, Tan=Tan, dl=dl, S2an=S2an, C0=oq * rho ** 2 * ka * cabs ** 2 * e1(1, 0)))
iw = max(range(len(rows)), key=lambda i: U(rows[i]['Nan']))
w = rows[iw]; cw = cells[iw]
Nan = w['Nan']
pr('  anchored priors: %d cells (sliver + geometric); worst cell [%.3e, %.3e] (delta = %.4e): qN_c + (1-q)[beta rho T_an = %s,'
   ' rho kappa |c| e1 = %s, rho kappa TV1 eps_g = %s] -> %s' % (len(rows), cw['A0a'], cw['A0b'], cw['delta_f'],
   nf(w['parts'][0]), nf(w['parts'][1]), nf(w['parts'][2]), nf(Nan, 8)))
for j in sorted(set([0, 1, len(rows) // 4, len(rows) // 2, 3 * len(rows) // 4, len(rows) - 1, iw])):
    pr('      cell [%.3e, %.3e] delta %.4e : T_an %s, theta_an %s' % (cells[j]['A0a'], cells[j]['A0b'], cells[j]['delta_f'],
       nf(rows[j]['Tan'], 6), nf(rows[j]['Nan'], 6)))
thB = iv.mpf(max(U(Ntz), max(U(rw['Nan']) for rw in rows)))
pr('  q N_c = %s ; theta_B = sup_{P in B} ||D(P)||_X <= %s' % (nf(q * Nc, 8), nf(thB, 8)))

# ------------------------------------------------------------------ contraction, caps
rmin = eta / (1 - thB)
okC = U(thB) < 1 and U(rmin) <= L(r) and U(r) < L(capNL) and U(r) < L(capG)
pr('[contraction] r_min = eta/(1-theta_B) = %s <= r = %s : %s   (caps NL %s, G\' %s)'
   % (nf(rmin, 8) if U(thB) < 1 else 'n/a', mp.nstr(L(r), 8), okC, U(r) < L(capNL), U(r) < L(capG)))

# ------------------------------------------------------------------ invariance of K_M
def S2tz(MM):
    ell = ellf(MM); bMM = b * MM
    return q * Nc2 * MM + oq * rho ** 2 * (be * Ttzf(ell) * MM + cabs ** 2 * V12(1, 0, 1, 0, ell)
                                          + 2 * cabs * V12(1, 0, eg_tz, bMM, ell) + V12(eg_tz, bMM, eg_tz, bMM, ell))
s2tz = S2tz(M); s2an = iv.mpf(max(U(rw['S2an'](M)) for rw in rows))
okI = U(s2tz) <= L(M) and U(s2an) <= L(M) and U(Mhat) <= L(M)
C0max = max(U(rw['C0']) for rw in rows)
pr('[invariance] Nc2 <= %s ; sup ||S(P)\'\'|| <= max(through-zero %s, anchored %s) vs M = %s ; ||Pihat\'\'|| = %s <= M : %s'
   % (nf(Nc2, 8), nf(s2tz), nf(s2an), mp.nstr(L(M), 6), nf(Mhat), okI))
pr('  largest anchored constant term (1-q) rho^2 kappa c^2 e1(1,0) = %s' % mp.nstr(C0max, 6))
lo_, hi_ = mp.mpf(0), mp.mpf(L(M))
for _ in (range(60) if okI else ()):
    mid = (lo_ + hi_) / 2; MM = iv.mpf(mid)
    if U(S2tz(MM)) <= mid and all(U(rw['S2an'](MM)) <= mid for rw in rows):
        hi_ = mid
    else:
        lo_ = mid
pr('  smallest M with S(B_M) in K_M (same engine envelopes): M_min %s' % ('<= ' + mp.nstr(hi_, 6) if okI else 'n/a'))
th2 = iv.mpf(U(q * Nc2 + oq * be * rho ** 2 * iv.mpf(max(U(Ttz), max(U(rw['Tan']) for rw in rows)))))
pr('[X2] theta2 = q Nc2 + (1-q) beta rho^2 max(T_an, T_tz) <= %s' % nf(th2, 8))
ok = okC and okI and U(thB) < 1
pr('[verdict] theta_B < 1: %s ; contraction radius: %s ; K_M invariance: %s  ->  %s' % (U(thB) < 1, okC, okI, 'PASS' if ok else 'FAIL'))
if ok:
    pr('  => S has a unique fixed point Pi* in B = {||P - Pihat||_X <= %s, ||P\'\'|| <= %s}; ||Pi* - Pihat||_X <= %s ;'
       ' ||Pi*\'\'|| <= %s   [Certified, given LEMMAS.md, CLOSE45.md and F95.md Lemmas LOC, TZ1\']'
       % (mp.nstr(L(r), 6), mp.nstr(L(M), 6), nf(rmin, 6), mp.nstr(hi_, 6)))
pr('total %.1fs' % (time.time() - t0))
open(OUT, 'w').write('\n'.join(LOG) + '\n')
