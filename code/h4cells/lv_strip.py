"""End strips: e in [e0, 1] (X_+ = e + 1 -> 2) and e in [-1, -e0] (X_- -> 2).  With tau = 1 - e0 and any constant a
on the end side (Atilde = A - a),
  int_strip |k(e) - k(e0)| de <= bk [ 2 int_{2-tau}^2 |Atilde|/(2-u) du + |Atilde(2-tau)| + int_{2-tau}^2 |R| du
                                       + tau ( 2 Am/(2-tau) + tau (Am/(2-tau)^2 + Rm/(2-tau)) ) ]  =: I_s,
(Fubini on the X-integrals; Am, Rm = max |A|, |R| over u in [0, tau] on the other side), hence
  int_strip |k_xi - k_N| <= tau |k_xi(e0) - k_N(e0)| + I_s(xi) + I_s(N).
End-type bounds on [2 - tau, 2] (path end with psi = 0 there, rho_d = (2-u)/4):
  |psi(u)| <= c_psi (2-u)^2, c_psi = e^{a_max tau} max|Delta|/8,  |A| <= c_psi PD/dmin (2-u)^2,  |B| <= c_psi Ph/dmin^2 (2-u)^2,
so int |A|/(2-u) <= cA tau^2/2, |A(2-tau)| <= cA tau^2, int |R| <= cB tau^3/3 + lam_max tau^2/8.
Anchor side (anchored rows): |A - a| <= K1 sqrt t + K2 t for t <= T, step enclosures beyond."""
import math, numpy as np
from r13_ia import IA, _up, _dn
import lv_enc as L
from r14_enc import Phi
from lv_kernel import absI, bk
INF = np.inf
def _m(I): return max(abs(float(np.min(I.lo))), abs(float(np.max(I.hi))))

def end_psi_bound(pd, side, tau):
    """rows of path pd within tau of the end m = 2 side (path end has psi = 0). Returns (JA, A0, JR) or None if the path
    does not reach that end."""
    u = np.maximum(np.abs(pd['mlo']), np.abs(pd['mhi'])); sgn = np.sign(pd['mlo'] + pd['mhi'])
    sel = (sgn == side) & (u >= 2.0 - tau - 1e-15)
    if not np.any(sel) or float(np.max(u[sel])) < 2.0 - 1e-6: return None
    D = IA(pd['D'].lo[sel], pd['D'].hi[sel]); De = pd['Delta']; De = absI(IA(De.lo[sel], De.hi[sel])); La = IA(pd['Lam'].lo[sel], pd['Lam'].hi[sel])
    DH = IA(np.array(float(D.lo.min())), np.array(float(D.hi.max()))); LH = IA(np.array(float(La.lo.min())), np.array(float(La.hi.max())))
    if float(LH.lo) <= 0.5 + 1e-6: return None
    dmin = float(_dn(De.lo.min())); dmax = float(_up(De.hi.max()))
    if dmin <= 0: return None
    amax = _up(_m(L.Phi_l(LH, DH))/dmin)
    cpsi = _up(math.exp(_up(amax*tau))*dmax/8.0*(1 + 1e-9))
    cA = _up(cpsi*_m(L.Phi_D(LH, DH))/dmin); cB = _up(cpsi*_m(Phi(LH, DH))/(dmin*dmin))
    JA = _up(cA*tau*tau/2.0); A0 = _up(cA*tau*tau); JR = _up(cB*tau**3/3.0 + float(LH.hi)*tau*tau/8.0)
    return JA, A0, JR

def anchor_side_bound(sl, loc, tau):
    """anchored rows (mlo, mhi, Hlo, Hhi, A, R, Adev) on the anchor side, Atilde = Adev = A - a."""
    tlo = loc['tlo']; thi = loc['thi']; K1 = loc['K1']; K2 = loc['K2']; T = loc['T']
    JA = 0.0; JR = 0.0; A0 = 0.0
    tmin = float(np.min(tlo))
    for i in range(len(sl)):
        a, b = float(tlo[i]), float(thi[i])
        if a >= tau: continue
        bb = min(b, tau); Ad = sl[i][6]; R = sl[i][5]; ad = max(abs(float(Ad.lo)), abs(float(Ad.hi))); r = max(abs(float(R.lo)), abs(float(R.hi)))
        if b <= T: jc = 2.0*K1*(math.sqrt(bb) - math.sqrt(a)) + K2*(bb - a)
        else: jc = INF
        jl = ad*math.log(bb/a) if a > 0 else INF
        JA += min(jc, jl); JR += r*(bb - a)
        if a <= tau <= b: A0 = max(A0, ad)
    i0 = int(np.argmin(tlo)); r0 = max(abs(float(sl[i0][5].lo)), abs(float(sl[i0][5].hi)))
    if tmin > T: return INF, INF, INF
    JA += 2.0*K1*math.sqrt(tmin) + K2*tmin; JR += r0*tmin          # the uncovered [0, tmin] next to the anchor
    return _up(JA*(1 + 1e-9)), A0, _up(JR*(1 + 1e-9))

def other_side(sl, side, tau):
    """max |A|, |R| over rows with u <= tau on side -side (a = 0 there)."""
    Am = 0.0; Rm = 0.0
    for r in sl:
        lo, hi = r[0], r[1]
        on = (hi <= 0) if side > 0 else (lo >= 0)
        if on and min(abs(lo), abs(hi)) <= tau:
            Am = max(Am, abs(float(r[4].lo)), abs(float(r[4].hi))); Rm = max(Rm, abs(float(r[5].lo)), abs(float(r[5].hi)))
    return Am, Rm

def strip_I(JA, A0, JR, Am, Rm, tau):
    return _up(bk*(2.0*JA + A0 + JR + tau*(2.0*Am/(2.0 - tau) + tau*(Am/(2.0 - tau)**2 + Rm/(2.0 - tau))))*(1 + 1e-9))

def strips_tz(paths, sl, tau):
    """I_+ and I_- for a tz box (every path end is a psi = 0 end)."""
    out = {}
    for side in (+1, -1):
        js = [end_psi_bound(pd, side, tau) for pd in paths]
        js = [j for j in js if j is not None]
        if not js: out[side] = INF; continue
        JA = max(j[0] for j in js); A0 = max(j[1] for j in js); JR = sum(j[2] for j in js)
        JA = sum(j[0] for j in js); A0 = sum(j[1] for j in js)
        Am, Rm = other_side(sl, side, tau)
        out[side] = strip_I(JA, A0, JR, Am, Rm, tau)
    return out

def strips_an(pd, sl, loc, tau):
    sa = 1 if loc['m_a'] > 0 else -1; out = {}
    for side in (+1, -1):
        if side == sa: JA, A0, JR = anchor_side_bound(sl, loc, tau)
        else:
            j = end_psi_bound(pd, side, tau)
            if j is None: out[side] = INF; continue
            JA, A0, JR = j
        Am, Rm = other_side([r[:6] for r in sl], side, tau)
        out[side] = strip_I(JA, A0, JR, Am, Rm, tau)
    return out
