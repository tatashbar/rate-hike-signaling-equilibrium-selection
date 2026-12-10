"""l4_b2_cert: b2_cert with rigorous elementary functions (CLOSE45.md, S4); writes l4_b2_cert_<f>.out.
Identical to b2_cert.py except: every exp/log/expm1/log1p/logaddexp/pow whose value enters a bound is replaced by
an outward enclosure of l4_rig (in the direction the bound needs), x**1.5 by x*sqrt(x) (IEEE sqrt is correctly
rounded), integer powers by repeated multiplication, and tz_exact carries gamma - 2 as an interval.  Calls that
only choose grids (geomspace, the vk grid) are unchanged.

Original docstring of b2_cert: certified slope-norm bound theta for D(Pi_L) at calibration B, n = 5.

    python3 b2_cert.py 0.4      (writes b2_cert_0.4.out)
    python3 b2_cert.py 0.95     (writes b2_cert_0.95.out)

theta <= q L_c + (1-q) max(N_tz, sup_p N_an(p)), with
  N_tz = beta rho [R + Phi_D((1+2 f_z(0))/(gamma-2) + k s/gamma)]      (H1 Thm 3.4 at D_L)
  N_an = beta rho [N1 + k s N2 + (1 + d0 + k s) N3]                  (BOUND2 Lemma 4)
  N1 <= R + 2 negmass,  N2 <= B* + t1,  N3 = |d T / d m0|              (BOUND2 Lemmas 2-5)
All quantities are upper bounds in outward-rounded arithmetic (b2_core).
"""
import sys, time, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # sibling modules under python3 -I
import numpy as np
import l4_rig as RIG
from l4_b2_core import (I, Calib, Profile, dn, up, iexp, ilog, iexpm1, isqrt, EPS_F, TINY,
                     sum_up, cumsum_bounds, suffix_bounds, gamma_n, fhat_up_on, fhat_lo_on,
                     fhat_float, FHMAX, FH_ERR, FZ0, LC, S_, RHO, BETA, from_fr)

T0 = time.time()
f = sys.argv[1] if len(sys.argv) > 1 else '0.4'
out = open(__file__.replace('.py', '_%s.out' % f), 'w')
def pow15_up(x):   # upper bound of x^{3/2}, x >= 0 (IEEE sqrt correctly rounded)
    return up(x * up(np.sqrt(x)))
def pow15_dn(x):
    return dn(x * dn(np.sqrt(x)))


def say(*a):
    s = ' '.join(str(x) for x in a); print(s); out.write(s + '\n'); out.flush()


def expu(x):  # upper bound of exp(x) for float x (x itself already an upper bound)
    return RIG.exp_hi(x)


def expl(x):  # lower bound of exp(x) (x a lower bound)
    return RIG.exp_lo(x)


def om_up(v):  # upper bound of 1 - e^{-v} = -expm1(-v) (v an upper bound)
    return -RIG.expm1_lo(-np.asarray(v, float))


def mu(*a):   # upper bound of a product of nonnegative floats
    r = a[0]
    for b in a[1:]:
        r = up(r * b)
    return r


def ml(*a):
    r = a[0]
    for b in a[1:]:
        r = np.maximum(dn(r * b), 0.0)     # products of nonnegative numbers stay >= 0
    return r


C = Calib(f)
SC = min(1.0, 19.7045 / float(C.gam.lo))      # grids scale with 1/gamma (SC = 1 at f = 0.4)
P = Profile(C, s_end=4.5 * SC, h=1e-3 * SC, s_geo1=6e-3 * SC)
N = P.N
say('BOUND2 certificate, calibration B = (s, rho, a) = (0.8, 0.5, 1), n = 5, f = %s' % f)
say('base point Pi_L = psi_hat p, psi_hat = %s, q_N = %s' % (C.psi, C.q))
say('D_L = %s = %.15f; k = %.12f; d0max = k Pbar - 1 = %.12f; switch prior p_s = 1/k = %.12f (scaled)'
    % (C.Dfr, float(C.Dfr), float(C.kfr), C.d0max.hi, C.ps.lo))
say('R = [%.15f, %.15f]  gamma = [%.12f, %.12f]  Phi_D(R) = %.12f  c_R = %.12f'
    % (C.R.lo, C.R.hi, C.gam.lo, C.gam.hi, C.PhiDR.hi, C.cR.hi))
say(P.report())

H = lambda a: float(np.max(a.hi)) if isinstance(a, I) else float(a)
g1 = float(C.gm1.lo)                     # gamma - 1 = a(R) = min a (lower bound)
Dhi = float(C.D.hi)
s1 = float(P.shi[1])
# ---------------------------------------------------------------- per-cell arrays
wup, wlo = P.wup, P.wlo                   # length N
aH = P.a.hi; aL = P.a.lo                  # index 1..N valid
PhiW = np.empty(N); PhiW[0] = float(P.PhiW0.hi); PhiW[1:] = mu(P.PhiD.hi[1:N], wup[1:])
dL = P.dL                                 # length N, int_cell Lambda'
# lower prefix sums of int a over cells: A_lo[k] = a(l_{k+1}) w_lo[k]
Alo = ml(aL[1:N + 1], wlo)
Slo, Shi = cumsum_bounds(Alo)            # S[m] = sum_{k<m} A_lo[k]
tL = mu(dL, expu(Shi[1:N + 1]))          # dL_k e^{S[k+1]}
CLlo, CLhi = cumsum_bounds(tL)
gN = 2 * gamma_n(N + 2)

def part_sum_up(i, j):
    """upper bound of sum_{k=i}^{j} tL_k (vector i, scalar j)."""
    return up(np.maximum(CLhi[j + 1] - CLlo[i], 0.0) + gN * CLhi[j + 1])

# ---------------------------------------------------------------- B* (Lemma 3)
t = time.time()
Bj = np.zeros(N)
Bj[0] = float((P.as0 * (P.PhiW0 + wup[0] * dL[0])).hi)
for j in range(1, N):
    ii = np.arange(j + 1)
    E = expu(up(Shi[ii + 1] - Slo[j]))
    Ti = up(mu(PhiW[ii], E) + mu(wup[ii], part_sum_up(ii, j), expu(-Slo[j])))
    u = up(P.shi[j + 1] - P.slo[ii])
    fac = om_up(u)
    Bj[j] = mu(aH[j], sum_up(mu(Ti, fac)))
jmax = int(np.argmax(Bj))
say('\n[Lemma 3] B(sigma) on the table: max %.8f at cell %d (sigma = %.4f); first cell %.3e'
    % (Bj.max(), jmax, P.slo[jmax], Bj[0]))
# tail sigma' >= s_N
ii = np.arange(N)
EN = expu(up(Shi[ii + 1] - Slo[N]))
TN = up(mu(PhiW, EN) + mu(wup, part_sum_up(ii, N - 1), expu(-Slo[N])))
rN = float(P.r.hi[N]); xN = I(P.x.lo[N], P.x.hi[N]); lN = P.l[N]
cLam = (P.r[N] * (C.R - C.r2) * 2.0 / xN).hi
kap1 = float(((lN - C.r2) * 2.0 / C.xR).lo)
assert kap1 > g1 + 0.5 and kap1 > 2
cp = up(cLam / dn(kap1 - g1))
I1 = up(sum_up(mu(TN, om_up(up(P.shi[N] - P.slo[ii])))) + mu(cp, P.shi[N]))
I0 = up(sum_up(mu(TN, expu(up(-(P.slo[N] - P.shi[ii + 1]))))) + cp)
MN = up(float(P.PhiD.hi[N]) + cp); aN = float(aH[N])
va = np.arange(0, 3 * SC, 1e-3 * SC); vb = va + 1e-3 * SC
G1 = I(g1); G = G1 + 1.0
Phiv = ((1.0 - iexp(-(G1 * I(vb)))) / G1 - (1.0 - iexp(-(G * I(vb)))) / G).hi
ftail = mu(aN, up(mu(MN, Phiv) + mu(expu(dn(-g1 * va)), up(I1 + mu(om_up(vb), I0)))))
ftail_inf = mu(aN, up(MN / dn(g1 * (g1 + 1)) + mu(expu(dn(-vb[-1] * g1)), up(I1 + I0))))
Bstar = max(Bj.max(), ftail.max(), ftail_inf)
say('  tail sigma >= s_N: M_N = %.10f, I1 = %.10f, I0 = %.10f, sup over v = %.8f (v >= v_max: %.8f)'
    % (MN, I1, I0, ftail.max(), ftail_inf))
say('  B* <= %.8f   (stationary value Phi_D(R)/gamma = %.8f; ratio %.4f)  [%.1fs]'
    % (Bstar, float((C.PhiDR / C.gam).hi), Bstar / float((C.PhiDR / C.gam).lo), time.time() - t))

# ---------------------------------------------------------------- constants for d0 cells
icut = int(np.searchsorted(P.slo, 1.5 * SC))
iM = int(np.searchsorted(P.slo, 3.5 * SC))
c2 = float(P.c2.lo); Ka = float(C.Ka.hi); Kb = float(P.Kb.hi)
XA = np.empty(N); Xa = np.empty(N)
em1 = RIG.expm1_hi(P.shi[1:N + 1])      # e^{s_{i+1}} - 1 (upper), length N
XA[1:] = mu(em1[1:], P.A1.hi[1:N], wup[1:])
Xa[1:] = mu(em1[1:], aH[1:N], wup[1:])
es1 = expu(s1)
XA[0] = mu(es1, up(Ka * s1 / c2 + up((0.5 * Ka + Kb) * 2 * np.sqrt(s1) * (1 + 1e-15)) / dn(pow15_dn(c2) * (1 - 1e-15))))
Xa[0] = mu(es1, up(Ka * s1 / c2))
jf = (P.A1 + P.a * P.r).hi                                   # j(sigma) = A1 + a (R - Lambda)
Cj = float((P.PhiD[N] * C.Ka * 4.0 / (xN * xN * C.xR) + (C.R - C.r2) * 2.0 / (xN * xN * xN)).hi) + aN
restJ_shape = up(sum_up(mu(em1[icut:], jf[icut:N], wup[icut:])) / g1
                 + mu(Cj, rN, expu(P.shi[N])) / dn((kap1 - 1) * g1))
# N3 shapes
N3w = np.zeros(N)
N3w[1:] = mu(up(up(em1[1:] * em1[1:]) * (1 + 1e-15)), P.Lp.hi[1:N], aH[1:N], wup[1:])
N3w0 = mu(up(up(es1 * es1) * (1 + 1e-15)), Ka, Kb, up(2.0 / 3.0 * pow15_up(s1) * (1 + 1e-15)) / dn(pow15_dn(c2) * (1 - 1e-15)))
N3tail = mu(FHMAX, aN, cLam, expu(2 * P.shi[N])) / dn(kap1 - 2)
# negmass prefix sums with upper a
Ahi = np.zeros(N); Ahi[1:] = mu(aH[1:N], wup[1:])
Shlo, Shhi = cumsum_bounds(Ahi)
# y-grid for the stationary tail of the negative mass
Yg = np.concatenate([[0.0], np.geomspace(1e-10, 2.0, 24000)])
Yg[-1] = 2.0
aM = float(aH[iM]); bM = float(P.b.hi[iM]); lamM = float(P.l.lo[iM])
fYup = fhat_up_on(Yg[:-1], Yg[1:]); fYlo = fhat_lo_on(Yg[:-1], Yg[1:])
# Q0(y) >= int_y^2 (y/z)^{a_M} fhat(z) dz, lower bound on y-cell c (y >= Y_c), by the backward recursion
#   Q_c = (Y_c/Y_{c+1})^{a} [Q_{c+1} + flo_{c+1} Y_{c+1} (1 - (Y_{c+1}/Y_{c+2})^{a-1})/(a-1)]
nYc = len(Yg) - 1
Q0c = np.zeros(nYc)                      # Q0c[c] for cells c = 0..nYc-1 (cell 0 unused)
for c in range(nYc - 2, 0, -1):
    # r1 <= (Y_c/Y_{c+1})^aM (lower bound), r2 >= (Y_{c+1}/Y_{c+2})^(aM-1) (upper bound, exponent rounded down),
    # and the divisor aM - 1 rounded up: (1 - r^s)/s is bounded below by (1 - r^{s_lo})/s_hi.
    r1 = float(RIG.exp_lo(dn(aM * RIG.log_lo(dn(Yg[c] / Yg[c + 1]))))) * (1 - 1e-13)
    s_lo = dn(aM - 1.0); s_hi = up(aM - 1.0)
    r2 = float(RIG.exp_hi(up(s_lo * RIG.log_hi(up(Yg[c + 1] / Yg[c + 2])))))
    inc = max(fYlo[c + 1], 0.0) * Yg[c + 1] * max(1.0 - r2 * (1 + 1e-13), 0.0) / s_hi * (1 - 1e-13)
    Q0c[c] = r1 * (Q0c[c + 1] + inc) * (1 - 1e-15)
coef = float((C.gm1 * lamM / C.D).lo)                        # (lambda_M g1 / D)


def neg_ytail(d0a, d0b):
    yM = d0a * float(RIG.expm1_lo(P.slo[iM])) * (1 - 1e-14)
    if yM >= 2.0:
        return 0.0
    # cell 0 = [0, 1e-10]
    tot = mu(bM, fYup[0], Yg[1]) if yM < Yg[1] else 0.0
    nc = len(Yg) - 1
    cs = np.arange(1, nc)                       # cells 1..nc-1 (last cell has no cells beyond)
    keep = Yg[cs + 1] > yM
    cs = cs[keep]
    Q0 = Q0c[cs]
    val = up(mu(bM, fYup[cs]) - ml(coef, Q0) / up(d0b + Yg[cs + 1]))
    val = np.maximum(val, 0.0)
    tot = up(tot + sum_up(mu(up(Yg[cs + 1] - Yg[cs]), val)))
    return tot


edges = np.concatenate([[0.0], np.geomspace(1e-4, up(C.d0max.hi), 1000)])
edges[-1] = up(C.d0max.hi)
k = float(C.k.hi); ks = up(k * 0.8 * (1 + 1e-15)); br = float(from_fr(BETA * RHO).hi)
Rh = float(C.R.hi)
say('\n[d0 cells] %d cells covering d0 in [0, %.12f] (m0 = 1 + d0 = k p); every 40th cell printed'
    % (len(edges) - 1, edges[-1]))
say('  %-23s %-11s %-11s %-11s %-11s %-11s %-11s' % ('d0 cell', 'negmass', 'N1', 't1', 'N2', 'N3', 'N_an'))
rows = []
for c in range(len(edges) - 1):
    d0a, d0b = float(edges[c]), float(edges[c + 1])
    zlo = dn(d0a * RIG.expm1_lo(P.slo[:N]))
    zhi = up(d0b * em1)
    fup = fhat_up_on(zlo, zhi); flo = fhat_lo_on(zlo, zhi)
    dup = up(d0b + np.minimum(zhi, 2.0)); dlo = dn(d0a + zlo)
    FDup = mu(fup, dup); FDlo = ml(flo, dlo)
    FDmax = mu(FHMAX, up(d0b + 2.0))
    # ---- t1 (Lemma 3, J-part)
    U = mu(FDup, wup, expu(-Slo[:N]))
    _, SU = suffix_bounds(U)
    V = mu(dL, expu(Shi[1:N + 1]), SU[:N])
    _, SV = suffix_bounds(V)
    i = np.arange(icut)
    first = mu(XA[i], expu(Shi[i + 1]), SU[i])
    second = mu(Xa[i], SV[i])
    tailJ = mu(FDmax / dn(g1), up(mu(XA[i], expu(up(Shi[i + 1] - Slo[N])))
                                  + mu(Xa[i], up(mu(part_sum_up(i, N - 1), expu(-Slo[N])) + rN))))
    t1 = up(sum_up(up(first + second + tailJ)) + mu(FDmax, restJ_shape))
    # ---- N3 (Lemma 5)
    N3 = up(sum_up(mu(N3w[1:], fup[1:])) + mu(N3w0, fup[0]) + N3tail)
    # ---- negative mass of k (Lemma 2)
    Wt = ml(FDlo, wlo, expl(-Shhi[1:N + 1]))
    SWlo, _ = suffix_bounds(Wt)
    ii = np.arange(1, iM)
    Qlo = ml(expl(Shlo[ii]), SWlo[ii + 1])
    val = up(mu(P.b.hi[ii], FDup[ii]) - ml(P.l.lo[ii], aL[ii + 1], Qlo) / Dhi)
    neg = up(sum_up(mu(wup[ii], np.maximum(val, 0.0))) + mu(FDup[0], PhiW[0]) + neg_ytail(d0a, d0b))
    N1 = up(Rh + 2 * neg)
    N2 = up(Bstar + t1)
    Nan = mu(br, up(N1 + mu(ks, N2) + mu(up(1 + d0b + ks), N3)))
    rows.append((d0a, d0b, neg, N1, t1, N2, N3, Nan))
    if c % 40 == 0 or c == len(edges) - 2:
        say('  [%.6f, %.6f]  %.3e  %.8f  %.3e  %.8f  %.3e  %.8f' % rows[-1])
rows = np.array(rows)
Nan_max = rows[:, 7].max()
say('  sup_p N_an <= %.8f (cell [%.6f, %.6f]); max negmass %.2e, max t1 %.2e, max N3 %.2e  [%.1fs]'
    % (Nan_max, *rows[np.argmax(rows[:, 7]), :2], rows[:, 2].max(), rows[:, 4].max(), rows[:, 6].max(),
       time.time() - T0))

# ---------------------------------------------------------------- through-zero side (H1 Thm 3.4 at D_L)
fz0 = I(float(FZ0)) + I(-1e-16, 1e-16)
Ntz = (from_fr(BETA * RHO) * (C.R + C.PhiDR * ((fz0 * 2.0 + 1.0) / C.gm2 + C.k * 0.8 / C.gam))).hi
say('\n[through-zero, H1 Thm 3.4 with D = D_L] N_tz <= %.8f' % Ntz)
# ---------------------------------------------------------------- through-zero, exact kernel (Lemma 6)
def fz_lo(wa, wb):          # lower bound of f_z on [wa, wb] (subset of [-1, 1]); f_z(w) = fhat(1 - w)
    return fhat_lo_on(dn(1.0 - wb), up(1.0 - wa))


def tz_exact(dm=1e-4, vmin=1e-3, ratio=1.01):
    """Lower bound of inf_{m0 in [0,1]} int min(A, B) dw, A = Phi_D (g-1) v^{g-2} J, B = c_R f_z."""
    t = time.time()
    gm2 = float(C.gm2.lo); gm2h = float(C.gm2.hi)       # g = gamma - 2 lies in [gm2, gm2h]
    PhiDl = float(C.PhiDR.lo); cRl = float(C.cR.lo)
    Ag = float((C.PhiDR * C.gm1).lo)
    vk = vmin * ratio ** np.arange(int(np.log(2.5 / vmin) / np.log(ratio)) + 2)
    vk = np.concatenate([[0.0], vk])
    ms = np.arange(0.0, 1.0, dm)
    worst = np.inf; arg = None
    for ma in ms:
        mb = min(ma + dm, 1.0)
        tot = 0.0
        for side in (+1, -1):
            if side > 0:
                w = mb + vk; L = 1.0 - mb
            else:
                w = ma - vk; L = 1.0 + ma
            K = int(np.searchsorted(vk, L, side='right'))      # cells k = 0..K-1 inside, last truncated
            if K < 2:
                continue
            if side > 0:
                wa = w[:K].copy(); wb = np.minimum(w[1:K + 1], 1.0)
                x1 = up(wa - ma); x2 = dn(wb - ma)            # z - ma at the cell ends (bounds for z - m0)
                vlo = dn(wa - mb)                            # v = w - m0 >= wa - mb
            else:
                wb = w[:K].copy(); wa = np.maximum(w[1:K + 1], -1.0)
                x1 = up(mb - wb); x2 = dn(mb - wa)
                vlo = dn(ma - wb)
            fl = fz_lo(wa, wb)
            # J(w) >= sum_{cells c beyond} fl_c int_c |z - m_far|^{1-g} dz,  m_far = ma (right) / mb (left)
            #       = sum fl_c [x1_c^{-g} - x2_c^{-g}]/g,  g = gamma - 2,  x1 < x2 the cell ends' distances.
            # A_lo(cell k) = Ag v_k^g J_lo = (Ag/g) sum_{c>k} fl_c x1_c^{-g} (1 - (x1_c/x2_c)^g) (v_k)^g,
            # evaluated in the log domain (suffix log-sum-exp); |g - gm2| <= 1e-11 is absorbed in the margin.
            # rigorous version (CLOSE45.md): all logs/exps enclosed, g in [gm2, gm2h] handled factor by factor
            le1l, le1h = RIG.log_b(x1); le2l, _ = RIG.log_b(x2)
            d12 = up(le1h - le2l)                                # >= log(x1/x2) (< 0)
            om = -RIG.expm1_hi(up(gm2 * d12))                    # <= 1 - (x1/x2)^g
            lfl = RIG.log_lo(np.maximum(fl, 0.0))
            lom = RIG.log_lo(np.maximum(om, 0.0))
            gle1 = up(np.where(le1h >= 0, gm2h * le1h, gm2 * le1h))   # >= g log x1
            with np.errstate(invalid='ignore'):
                ell = dn(dn(lfl + lom) - gle1)                   # <= log(fl (1 - (x1/x2)^g) x1^{-g}), -inf allowed
            fin = np.isfinite(ell)
            pos = vlo > 0
            Alo = np.zeros(K)
            if np.any(fin):
                Mx = float(ell[fin].max())
                ec = np.where(fin, RIG.exp_lo(np.where(fin, dn(ell - Mx), -800.0)), 0.0)
                Slo_, _ = suffix_bounds(ec)                       # Slo_[k] <= sum_{c >= k} ec_c
                Sgt = np.concatenate([Slo_[1:K], [0.0]])          # sum over c > k
                lS = RIG.log_lo(np.maximum(Sgt, 0.0))
                lv = RIG.log_lo(np.where(pos, vlo, 1.0))
                glv = dn(np.where(lv >= 0, gm2 * lv, gm2h * lv))  # <= g log v
                with np.errstate(invalid='ignore'):
                    arg = dn(dn(glv + lS) + Mx)
                ok_ = pos & np.isfinite(arg)
                AgG = dn(Ag / gm2h)                               # <= Ag / g
                Alo = np.where(ok_, dn(RIG.exp_lo(np.where(ok_, np.minimum(arg, 700.0), -800.0)) * AgG), 0.0)
            Blo = cRl * fl * (1 - 1e-15)
            width = np.maximum(dn(wb - wa), 0.0)
            tot += float(np.sum(np.minimum(Alo, Blo) * width)) * (1 - 1e-12)
        if tot < worst:
            worst, arg = tot, ma
    return worst, arg, time.time() - t


mn, marg, ttz = tz_exact(dm=1e-4 if SC == 1.0 else 2e-5)
NtzX = (from_fr(BETA * RHO) * (C.PhiDR + C.cR - I(dn(2 * mn)) + C.PhiDR * C.k * 0.8 / C.gam)).hi
say('[through-zero, exact kernel] inf_m0 int min(A,B) >= %.8f (at m0 cell starting %.4f; c_R = %.8f)'
    % (mn, marg, C.cR.lo))
say('  sup_m0 int|R f_z + Phi_D d_wK| <= Phi_D + c_R - 2 int min = %.8f (vs R = %.8f)'
    % (float((C.PhiDR + C.cR - I(dn(2 * mn))).hi), C.R.hi))
say('  N_tz <= beta rho [ that + Phi_D k s / gamma ] = %.8f   [%.1fs]' % (NtzX, ttz))
Ntz = min(Ntz, NtzX)
# ---------------------------------------------------------------- constrained block, exact kernel (Lemma 7)
from math import comb, factorial


def ipw(x, k):
    """x**k by repeated multiplication (k >= 0 integer; k - 1 roundings, covered by the margin below)."""
    r = np.ones_like(np.asarray(x, float)) if k == 0 else x
    for _ in range(k - 1):
        r = r * x
    return r


def unif_sum_density(x, groups):
    """density of a sum of independent centred uniforms; groups = [(count, half-width)], float x.
    Inclusion-exclusion over (i, j) counts; returns value and an absolute error bound."""
    (n1, h1), (n2, h2) = groups if len(groups) == 2 else (groups[0], (0, 0.0))
    n = n1 + n2; left = -(n1 * h1 + n2 * h2)
    prodw = ipw(2 * h1, n1) * ipw(2 * h2, n2)
    v = np.zeros_like(x); amax = np.zeros_like(x); ader = np.zeros_like(x)
    for i in range(n1 + 1):
        for j in range(n2 + 1):
            t = np.maximum(x - left - 2 * h1 * i - 2 * h2 * j, 0.0)
            cf = comb(n1, i) * comb(n2, j)
            term = (-1) ** (i + j) * cf * ipw(t, n - 1)
            v = v + term; amax = amax + np.abs(term)
            ader = ader + cf * (n - 1) * ipw(t, n - 2)      # sensitivity to the rounding of t
    den = factorial(n - 1) * prodw
    # relative error of each term (pow + sums) and absolute error from |delta t| <= 1e-15
    return v / den, (amax * 64 * float(np.ldexp(1.0, -52)) * (n + 4) + ader * 1e-15 * 1.01) / den + 1e-300


def dens_lo(fun, a, b):
    """lower bound of a symmetric unimodal density on [a, b] (min at an endpoint)."""
    va, ea = fun(a); vb, eb = fun(b)
    return np.maximum(np.minimum(va - ea, vb - eb), 0.0)


def constrained_exact(du=5e-4, dd=5e-4):
    t = time.time()
    rho = float(RHO)
    f1 = lambda x: unif_sum_density(x, [(4, 0.2 * rho), (0, 0.0)])                 # rho e
    f2 = lambda x: unif_sum_density(x, [(4, 0.2 * rho * rho), (4, 0.2 * rho)])     # rho^2 e + rho e'
    cA = float((from_fr((1 + BETA + SIGMA * KAPPA) * RHO)).lo)
    cB = float(from_fr(BETA * RHO * RHO).lo)
    ua = np.arange(-0.4, 0.4, du); ub = ua + du
    A_lo = cA * dens_lo(f1, ua, ub) * (1 - 1e-15)
    worst = np.inf; arg = None
    for da in np.arange(0.0, 0.2, dd):
        db = da + dd
        B_lo = cB * dens_lo(f2, ua + da, ub + db) * (1 - 1e-15)       # f2 is unimodal: min at an end
        m = float(np.sum(np.minimum(A_lo, B_lo))) * du * (1 - 1e-12)
        if m < worst:
            worst, arg = m, da
    Nc = (from_fr((1 + BETA + SIGMA * KAPPA) * RHO + BETA * RHO * RHO) - I(worst) * 2.0).hi
    return Nc, worst, arg, time.time() - t


from l4_b2_core import SIGMA, KAPPA
Nc, cmin, carg, tc = constrained_exact()
say('\n[constrained block, exact kernel] inf_p int min(A_c, B_c) >= %.8f (at shift p/4 = %.4f)' % (cmin, carg))
say('  N_c = sup_p int|(1+b+sk) rho f_{rho e} - b rho^2 f_{rho^2 e + rho e\'}| <= %.8f (crude L_c = %.6f)  [%.1fs]'
    % (Nc, float(LC), tc))
# ---------------------------------------------------------------- assembly
q = float(C.q); qI = I(dn(q), up(q))
Lc = I(dn(min(float(LC), Nc)), up(min(float(LC), Nc)))
Nu = max(Ntz, Nan_max)
theta = (qI * Lc + (1.0 - qI) * I(Nu)).hi
Kb_ = up(1.0 / dn(1.0 - theta))
say('\n[assembly] q_N N_c = %.8f; (1-q_N) max(N_tz, N_an) = %.8f' % ((qI * Lc).hi, ((1.0 - qI) * I(Nu)).hi))
say('  theta(Pi_L) <= %.8f  =>  ||(I - D(Pi_L))^{-1}||_slope <= 1/(1-theta) = %.6f' % (theta, Kb_))
say('  (anchored side alone would give %.8f; through-zero side alone %.8f)'
    % ((qI * Lc + (1.0 - qI) * I(Nan_max)).hi, (qI * Lc + (1.0 - qI) * I(Ntz)).hi))
say('total time %.1fs' % (time.time() - T0))
np.save(__file__.replace('.py', '_%s_rows.npy' % f), rows)
