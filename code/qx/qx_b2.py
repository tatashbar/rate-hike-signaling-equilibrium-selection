"""qx_b2: = qm_b2 (QM.md, BOUND2 data of the linear anchored field at constant field D, virtual priors), with ONE change:
the Q0c recurrence of Lemma 2's y-tail (24000 scalar calls of l4_rig exp/log) is evaluated with the SAME elementwise
outward-rounded operations on arrays, followed by the same float recurrence.  Every float is identical to qm_b2's
(checked bitwise by qx_b2_check.py); only the run time changes (about 47 s -> 20 s per D).  Imported by qx_chain.py.
Original docstring of qm_b2 follows.

qm_b2 <D> <d0top> [ncells] [h] [tag]: BOUND2-type data of the LINEAR anchored field with constant field D,
for anchor offsets d0 in [0, d0top], with NO reference to a gap point f and no requirement d0 <= k Pbar - 1
("virtual priors", QM.md section 2).  Writes qm_b2_<tag>.out and qm_b2_<tag>.json.

For the linear field Delta(m) = (1-D)(m - m0), m0 = 1 + d0 > 1 (anchored at the type edge w = 1), the kernel
quantities of BOUND2.md Lemmas 1-5 depend on D and d0 only; they never use that m0 = k p for some p <= Pbar.
We certify, exactly as l4_b2_cert.py (rigorous elementary functions l4_rig, the same code, copied), per d0 cell:
    negmass (Lemma 2: int k_-),  N1 = R + 2 negmass >= ||T||_TV,  t1, N2 = B* + t1 >= int |d_{m0} K|  (Lemma 3),
    N3 >= |d_{m0} T|  (Lemma 5),
and one NEW quantity, the defect density of the linear profile (QM.md Lemma DEF):
    RmT >= R - T(d0) = int_0^2 fhat(y) [ (R - Lambda(sigma)) + (e^sigma - 1) Lambda'(sigma) ] dy,  sigma = ln(1 + y/d0),
bounded cell by cell on the profile table (int_cell Lambda' = l_{k+1} - l_k, so no pointwise Lambda' is needed),
with the tail sigma >= sigma_N bounded by R - Lambda <= (R - l_N) e^{-kappa1 (sigma - sigma_N)},
Lambda' <= cLam e^{-kappa1 (sigma - sigma_N)}, kappa1 = 2 (l_N - r2)/x_R > 2.
The through-zero (Lemma 6) and constrained (Lemma 7) parts of l4_b2_cert are not needed (they are P-/q-free or
replaced by the TZ1'/TZ3 rows) and are not run.
"""
import os, sys, time, json
import numpy as np
from fractions import Fraction as Fr
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import l4_rig as RIG
from l4_b2_core import (I, Profile, dn, up, iexp, cumsum_bounds, suffix_bounds, gamma_n, fhat_up_on, fhat_lo_on,
                        FHMAX, sum_up)
from l4_b3_core import CalibD, fhat_up_on_loc


def expu(x): return RIG.exp_hi(x)
def expl(x): return RIG.exp_lo(x)
def om_up(v): return -RIG.expm1_lo(-np.asarray(v, float))
def pow15_up(x): return up(x * up(np.sqrt(x)))
def pow15_dn(x): return dn(x * dn(np.sqrt(x)))
def mu(*a):
    r = a[0]
    for b in a[1:]:
        r = up(r * b)
    return r
def ml(*a):
    r = a[0]
    for b in a[1:]:
        r = np.maximum(dn(r * b), 0.0)
    return r


def b2_data(Dfr, edges, h=1e-3, say=print):
    """BOUND2 anchored data at constant field D for the d0 cells [edges[i], edges[i+1]]."""
    T0 = time.time()
    C = CalibD(Fr(Dfr))
    SC = min(1.0, 19.7045 / float(C.gam.lo))
    P = Profile(C, s_end=4.5 * SC, h=h * SC, s_geo1=6e-3 * SC)
    N = P.N
    say('qm_b2: D = %s = %.15f ; R = [%.15f, %.15f] ; gamma = [%.10f, %.10f] ; Phi_D(R) = %.12f'
        % (Fr(Dfr), float(Fr(Dfr)), C.R.lo, C.R.hi, C.gam.lo, C.gam.hi, C.PhiDR.hi))
    say('  ' + P.report())
    g1 = float(C.gm1.lo); Dhi = float(C.D.hi); s1 = float(P.shi[1])
    wup, wlo = P.wup, P.wlo
    aH = P.a.hi; aL = P.a.lo
    PhiW = np.empty(N); PhiW[0] = float(P.PhiW0.hi); PhiW[1:] = mu(P.PhiD.hi[1:N], wup[1:])
    dL = P.dL
    Alo = ml(aL[1:N + 1], wlo)
    Slo, Shi = cumsum_bounds(Alo)
    tL = mu(dL, expu(Shi[1:N + 1]))
    CLlo, CLhi = cumsum_bounds(tL)
    gN = 2 * gamma_n(N + 2)

    def part_sum_up(i, j):
        return up(np.maximum(CLhi[j + 1] - CLlo[i], 0.0) + gN * CLhi[j + 1])
    # ---------------------------------------------------------------- B* (BOUND2 Lemma 3), as l4_b2_cert
    Bj = np.zeros(N)
    Bj[0] = float((P.as0 * (P.PhiW0 + wup[0] * dL[0])).hi)
    for j in range(1, N):
        ii = np.arange(j + 1)
        E = expu(up(Shi[ii + 1] - Slo[j]))
        Ti = up(mu(PhiW[ii], E) + mu(wup[ii], part_sum_up(ii, j), expu(-Slo[j])))
        u = up(P.shi[j + 1] - P.slo[ii])
        Bj[j] = mu(aH[j], sum_up(mu(Ti, om_up(u))))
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
    say('  [Lemma 3] B* <= %.8f (stationary Phi_D(R)/gamma = %.8f) [%.1fs]'
        % (Bstar, float((C.PhiDR / C.gam).hi), time.time() - T0))
    # ---------------------------------------------------------------- d0-cell constants, as l4_b2_cert
    icut = int(np.searchsorted(P.slo, 1.5 * SC))
    iM = int(np.searchsorted(P.slo, 3.5 * SC))
    c2 = float(P.c2.lo); Ka = float(C.Ka.hi); Kb = float(P.Kb.hi)
    XA = np.empty(N); Xa = np.empty(N)
    em1 = RIG.expm1_hi(P.shi[1:N + 1])
    XA[1:] = mu(em1[1:], P.A1.hi[1:N], wup[1:])
    Xa[1:] = mu(em1[1:], aH[1:N], wup[1:])
    es1 = expu(s1)
    XA[0] = mu(es1, up(Ka * s1 / c2 + up((0.5 * Ka + Kb) * 2 * np.sqrt(s1) * (1 + 1e-15)) / dn(pow15_dn(c2) * (1 - 1e-15))))
    Xa[0] = mu(es1, up(Ka * s1 / c2))
    jf = (P.A1 + P.a * P.r).hi
    Cj = float((P.PhiD[N] * C.Ka * 4.0 / (xN * xN * C.xR) + (C.R - C.r2) * 2.0 / (xN * xN * xN)).hi) + aN
    restJ_shape = up(sum_up(mu(em1[icut:], jf[icut:N], wup[icut:])) / g1
                     + mu(Cj, rN, expu(P.shi[N])) / dn((kap1 - 1) * g1))
    N3w = np.zeros(N)
    N3w[1:] = mu(up(up(em1[1:] * em1[1:]) * (1 + 1e-15)), P.Lp.hi[1:N], aH[1:N], wup[1:])
    N3w0 = mu(up(up(es1 * es1) * (1 + 1e-15)), Ka, Kb, up(2.0 / 3.0 * pow15_up(s1) * (1 + 1e-15)) / dn(pow15_dn(c2) * (1 - 1e-15)))
    N3tail = mu(FHMAX, aN, cLam, expu(2 * P.shi[N])) / dn(kap1 - 2)
    Ahi = np.zeros(N); Ahi[1:] = mu(aH[1:N], wup[1:])
    Shlo, Shhi = cumsum_bounds(Ahi)
    Yg = np.concatenate([[0.0], np.geomspace(1e-10, 2.0, 24000)])
    Yg[-1] = 2.0
    aM = float(aH[iM]); bM = float(P.b.hi[iM]); lamM = float(P.l.lo[iM])
    fYup = fhat_up_on(Yg[:-1], Yg[1:]); fYlo = fhat_lo_on(Yg[:-1], Yg[1:])
    nYc = len(Yg) - 1
    Q0c = np.zeros(nYc)
    # qx_b2: the same elementwise operations as qm_b2, evaluated as arrays (identical floats), then the recurrence
    cc = np.arange(1, nYc - 1)
    s_lo = dn(aM - 1.0); s_hi = up(aM - 1.0)
    R1 = RIG.exp_lo(dn(aM * RIG.log_lo(dn(Yg[cc] / Yg[cc + 1])))) * (1 - 1e-13)
    R2 = RIG.exp_hi(up(s_lo * RIG.log_hi(up(Yg[cc + 1] / Yg[cc + 2]))))
    INC = np.maximum(fYlo[cc + 1], 0.0) * Yg[cc + 1] * np.maximum(1.0 - R2 * (1 + 1e-13), 0.0) / s_hi * (1 - 1e-13)
    R1l = R1.tolist(); INCl = INC.tolist(); q0 = 0.0
    for i in range(len(cc) - 1, -1, -1):
        q0 = R1l[i] * (q0 + INCl[i]) * (1 - 1e-15)
        Q0c[i + 1] = q0
    coef = float((C.gm1 * lamM / C.D).lo)

    def neg_ytail(d0a, d0b):
        yM = d0a * float(RIG.expm1_lo(P.slo[iM])) * (1 - 1e-14)
        if yM >= 2.0:
            return 0.0
        tot = mu(bM, fYup[0], Yg[1]) if yM < Yg[1] else 0.0
        nc = len(Yg) - 1
        cs = np.arange(1, nc)
        cs = cs[Yg[cs + 1] > yM]
        Q0 = Q0c[cs]
        val = up(mu(bM, fYup[cs]) - ml(coef, Q0) / up(d0b + Yg[cs + 1]))
        val = np.maximum(val, 0.0)
        return up(tot + sum_up(mu(up(Yg[cs + 1] - Yg[cs]), val)))
    # ---------------------------------------------------------------- defect density (QM.md Lemma DEF), new
    esh = expu(P.shi[1:N + 1])                 # e^{sigma_hi} per cell
    esl = expl(P.slo[:N])
    rk = P.r.hi[:N]                            # R - l_k >= R - Lambda on cell k
    dLk = P.dL                                 # int_cell Lambda'
    eN = expu(P.shi[N])
    tailDef = up(mu(FHMAX, up(mu(rN, eN) / dn(kap1 - 1.0))) + mu(FHMAX, up(mu(cLam, eN, eN) / dn(kap1 - 2.0))))

    def defect(d0a, d0b):
        # int_cell fhat (R - Lambda) dy <= fhat_up (R - l_k) d0b (e^{s_hi} - e^{s_lo});
        # int_cell fhat (e^s - 1) Lambda' dy <= fhat_up (e^{s_hi} - 1) e^{s_hi} d0b (l_{k+1} - l_k)  (dy = d0 e^s ds)
        zlo = dn(d0a * RIG.expm1_lo(P.slo[:N])); zhi = up(d0b * em1)
        keep = zlo < 2.0
        fu = fhat_up_on_loc(np.minimum(zlo, 2.0), np.minimum(zhi, 2.0))
        t_a = mu(fu, rk, np.maximum(up(esh - esl), 0.0))
        t_b = mu(fu, em1, esh, dLk)
        s = sum_up(np.where(keep, up(t_a + t_b), 0.0))
        return float(up(mu(d0b, up(s + tailDef))))
    # ---------------------------------------------------------------- the cells
    Rh = float(C.R.hi)
    rows = []
    for c in range(len(edges) - 1):
        d0a, d0b = float(edges[c]), float(edges[c + 1])
        zlo = dn(d0a * RIG.expm1_lo(P.slo[:N]))
        zhi = up(d0b * em1)
        fup_ = fhat_up_on(zlo, zhi); flo = fhat_lo_on(zlo, zhi)
        dup = up(d0b + np.minimum(zhi, 2.0)); dlo = dn(d0a + zlo)
        FDup = mu(fup_, dup); FDlo = ml(flo, dlo)
        FDmax = mu(FHMAX, up(d0b + 2.0))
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
        N3 = up(sum_up(mu(N3w[1:], fup_[1:])) + mu(N3w0, fup_[0]) + N3tail)
        Wt = ml(FDlo, wlo, expl(-Shhi[1:N + 1]))
        SWlo, _ = suffix_bounds(Wt)
        ii = np.arange(1, iM)
        Qlo = ml(expl(Shlo[ii]), SWlo[ii + 1])
        val = up(mu(P.b.hi[ii], FDup[ii]) - ml(P.l.lo[ii], aL[ii + 1], Qlo) / Dhi)
        neg = up(sum_up(mu(wup[ii], np.maximum(val, 0.0))) + mu(FDup[0], PhiW[0]) + neg_ytail(d0a, d0b))
        N1 = up(Rh + 2 * neg)
        N2 = up(Bstar + t1)
        rows.append([d0a, d0b, float(neg), float(N1), float(t1), float(N2), float(N3), defect(d0a, d0b)])
    say('  %d d0 cells on [%.3e, %.3e]; max negmass %.3e, max N1 %.10f, max t1 %.3e, max N3 %.3e, max RmT %.3e [%.1fs]'
        % (len(rows), edges[0], edges[-1], max(r[2] for r in rows), max(r[3] for r in rows), max(r[4] for r in rows),
           max(r[6] for r in rows), max(r[7] for r in rows), time.time() - T0))
    return dict(D=str(Fr(Dfr)), R=[float(C.R.lo), float(C.R.hi)], gam=[float(C.gam.lo), float(C.gam.hi)],
                Bstar=float(Bstar), rows=rows, h=h, N=int(N), time=time.time() - T0)


def rows_upto(d, d0v):
    """max of each column over the cells meeting [0, d0v] (cells must cover it)."""
    rs = [r for r in d['rows'] if r[0] <= d0v]
    assert rs and max(r[1] for r in rs) >= d0v, 'b2 cells do not cover d0 <= %g' % d0v
    return dict(neg=max(r[2] for r in rs), N1=max(r[3] for r in rs), t1=max(r[4] for r in rs),
                N2=max(r[5] for r in rs), N3=max(r[6] for r in rs), RmT=max(r[7] for r in rs))


def default_edges(d0top, n):
    e = np.concatenate([[0.0], np.geomspace(min(1e-6, d0top / 10), d0top, n)])
    e[-1] = up(d0top)
    return e


if __name__ == '__main__':
    Dfr = Fr(sys.argv[1]); d0top = float(sys.argv[2])
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 200
    h = float(sys.argv[4]) if len(sys.argv) > 4 else 1e-3
    tag = sys.argv[5] if len(sys.argv) > 5 else 'DM'
    LOG = []
    def say(*a):
        s = ' '.join(str(x) for x in a); print(s, flush=True); LOG.append(s)
    d = b2_data(Dfr, default_edges(d0top, n), h, say)
    for r in d['rows'][::max(1, len(d['rows']) // 12)] + [d['rows'][-1]]:
        say('  d0 [%.4e, %.4e]: negmass %.3e N1 %.12f t1 %.3e N2 %.10f N3 %.3e RmT %.3e' % tuple(r))
    json.dump(d, open(os.path.join(HERE, 'qx_b2_%s.json' % tag), 'w'), indent=0)
    open(os.path.join(HERE, 'qx_b2_%s.out' % tag), 'w').write('\n'.join(LOG) + '\n')
