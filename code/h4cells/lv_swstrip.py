"""Switch-side end strip in switch cells: e in [e0, 1] with X0 = e0 + 1 = b0 - 1e-4 (side s, |u| = |m|).

Direct form (no integration by parts on side s): k(e) - k(e0) has side-s part -bk int_{X0}^{X} C/(2-u) du,
C = A' + B + lam rho_d, so by Fubini  int_{e0}^1 |side-s part| de <= bk int_{X0}^2 |C| du.  The other side keeps the
IBP form (Am, Rm on |u| <= tau), as in lv_strip.strip_I.

In chi = psi/w (w = 2 lam - 1) form (checked in float against lv_kernel's C):
   C = rho_d (w - 1)/(2w) + chi Q/(2 Delta^2),  Q = (1 + 2(1-D)w)(1+w^2)/w + G - (1+w^2)(1-D),
   G = D(1-w) - (1-D) w (1+w) = w Phi,   chi' = -b chi - f,  b = -(1 + 2(1-D)w)/(w Delta),  f = Delta rho_d/w,
   d(w^2)/du = 2G/Delta.
Rows of the switch box B' = [b0, Bhi] on [Xs, 2] (Xs = upper end of a computed row below X0):
 - tz kind, zero m0 in [b0, 2): lam in [lam*min, lam*max] on the whole [Xs, 2] (invariant both ways from lam(m0) = lam*);
   down side: |chi(u)| <= |chi(Xs)| (r/rX)^g + Mchi, up side: chi(2) = 0 (psi(2) = 0, w(2) > 0) and
   |chi(u)| <= (1-Dlo)^2/4 [r'^2 v + 2 v r'^2/(g-2) + r'^3/(g-3)]   (r' = u - m0, v = 2 - u).
 - anchored, d = Delta(2) in [-(Bhi-2)(1-Dlo), 0]: lam(2) = 1/2, lam in [1/2, lam*max] going down; virtual zero
   z' = 2 + |d|/(1-Dlo) in [2, Bhi], |Delta(u)| in [(1-Dhi)(z'-u), (1-Dlo)(z'-u)]; while w <= w1 (< w*min),
   d(w^2)/dt >= 2 Gmin/|Delta|, so w^2 >= min(w1^2, 2 Gmin (2-u)/((1-Dlo)(z'-u))).
 Down side (both kinds, r = z' - u, rX = z' - Xs):  b >= g/r with g = (1/wmax + 2(1-Dhi))/(1-Dlo), so the weight
   exp(-int b) <= (r/rX)^g and, with phi(s) = (1-Dlo)^2 (z'-s)^2 (2-s)/4 >= |f|/b and integration by parts,
   |chi(u)| <= |chi(Xs)| (r/rX)^g + (1-Dlo)^2/4 [r^2 v + 3 r^3/(g-3) + 2 (2-z')_+ r^2/(g-2)].
Everything below is a sum of positive terms evaluated at the worst ends of small (u, z') cells."""
import math, numpy as np
from r13_ia import IA, _up, _dn
from r14_enc import lamstar
from lv_kernel import bk
import lv_strip as LS
INF = np.inf

def _consts(Dlo, Dhi):
    LSt = lamstar(IA(np.array([Dlo]), np.array([Dhi])))
    wmax = float(_up(2.0*float(LSt.hi[0]) - 1.0)); wsmin = float(_dn(2.0*float(LSt.lo[0]) - 1.0))
    g = float(_dn((1.0/wmax + 2.0*(1.0 - Dhi))/(1.0 - Dlo)))*(1 - 1e-12)
    Q1 = _up((1.0 + 2.0*(1.0 - Dlo)*wmax)*(1.0 + wmax*wmax)); Q2 = _up(max(Dhi, (1.0 - Dlo)*wmax*(1.0 + wmax)) + (1.0 + wmax*wmax)*(1.0 - Dlo))
    return wmax, wsmin, g, float(Q1), float(Q2)

def J_switch(Xs, cX, Dlo, Dhi, Bhi, b0, w1frac=0.6, NU=3000, NZ=60):
    """upper bound of int_{Xs}^2 |C| du over both kinds; returns (J, J_tz, J_an, info)."""
    wmax, wsmin, g, Q1, Q2 = _consts(Dlo, Dhi)
    if g <= 3.2: return INF, INF, INF, dict(g=g)
    a2 = (1.0 - Dlo)**2/4.0; ih2 = 1.0/(1.0 - Dhi)**2
    w1 = w1frac*wsmin; Gmin = float(_dn(Dlo*(1.0 - w1) - (1.0 - Dlo)*w1*(1.0 + w1)))
    if Gmin <= 0: return INF, INF, INF, dict(Gmin=Gmin)
    cw = (1.0 - Dlo)/(2.0*Gmin)
    fr = np.linspace(0.0, 1.0, NU + 1); uu = Xs + (2.0 - Xs)*(1.0 - (1.0 - fr)**2); uu[-1] = 2.0
    ua = uu[:-1]; ub = uu[1:]; va = 2.0 - ua; vb = 2.0 - ub; du = ub - ua
    sq = 2.0*(np.sqrt(va) - np.sqrt(vb))
    # anchored: z' in [2, Bhi]
    Jan = 0.0
    if Bhi > 2.0:
        zz = np.linspace(2.0, Bhi, NZ + 1)
        for za, zb in zip(zz[:-1], zz[1:]):
            rh = zb - ua; rX = za - Xs
            K = (cX*rh**(g - 2.0)/rX**g + a2*(va + 3.0*rh/(g - 3.0)))*ih2
            T2 = 0.5*K*((Q1/w1 + Q2)*du + Q1*np.sqrt(cw*rh)*sq)
            T1 = (va/(8.0*w1) + np.sqrt(va*rh*cw)/8.0)*du
            Jan = max(Jan, float(np.sum(T1 + T2)))
    else:
        zb = 2.0
    # through-zero: m0 = z' in [b0, 2)
    Jtz = 0.0
    zz = np.linspace(b0, 2.0, NZ + 1)
    iw = 1.0/wsmin
    for za, zb in zip(zz[:-1], zz[1:]):
        rX = za - Xs
        dn = ua < zb; up = ub > za
        rh = np.maximum(zb - ua, 0.0)
        Kd = (cX*rh**(g - 2.0)/rX**g + a2*(va + 3.0*rh/(g - 3.0) + 2.0*(2.0 - za)/(g - 2.0)))*ih2
        rp = np.maximum(ub - za, 0.0)
        Ku = a2*ih2*(va*(1.0 + 2.0/(g - 2.0)) + rp/(g - 3.0))
        K = np.maximum(np.where(dn, Kd, 0.0), np.where(up, Ku, 0.0))
        T = (va/(8.0*wsmin) + 0.5*K*(Q1*iw + Q2))*du
        Jtz = max(Jtz, float(np.sum(T)))
    J = _up(max(Jan, Jtz)*(1 + 1e-9))
    return float(J), Jtz, Jan, dict(wmax=wmax, wsmin=wsmin, g=g, Q1=Q1, Q2=Q2, w1=w1, Gmin=Gmin)

def strip_switch_box(pd, psr, sl, side, X0, Bhi, b0, look=0.05, direct_other=True):
    """bk (J + other side) for the switch-box branch pd (side = sign of the switch end)."""
    u = np.maximum(np.abs(pd['mlo']), np.abs(pd['mhi'])); ul = np.minimum(np.abs(pd['mlo']), np.abs(pd['mhi']))
    onside = side*(pd['mlo'] + pd['mhi']) > 0
    best = (INF, None)
    cand = np.where(onside & (u <= X0) & (ul >= X0 - look) & (pd['Lam'].lo > 0.5 + 1e-9))[0]
    for i in cand:
        if psr[i] is None: continue
        ps = max(abs(float(psr[i].lo)), abs(float(psr[i].hi))); wl = float(_dn(2.0*float(pd['Lam'].lo[i]) - 1.0))
        if not np.isfinite(ps) or wl <= 0: continue
        cX = float(_up(ps/wl)); Xs = float(u[i])
        Dlo = float(pd['Dcl'][i]); Dhi = float(pd['Dch'][i])
        J, Jt, Ja, info = J_switch(Xs, cX, Dlo, Dhi, Bhi, b0)
        if J < best[0]: best = (J, dict(info, Xs=Xs, cX=cX, Dlo=Dlo, Dhi=Dhi, Jtz=Jt, Jan=Ja))
    J, info = best
    tau = 2.0 - X0
    Am, Rm = LS.other_side(sl, side, tau)
    oth = tau*(2.0*Am/(2.0 - tau) + tau*(Am/(2.0 - tau)**2 + Rm/(2.0 - tau)))
    Cm = other_side_C([pd], [psr], side, tau) if direct_other else INF
    oth = min(oth, other_term_direct(Cm, tau))
    I = _up(bk*(J + oth)*(1 + 1e-9))
    return float(I), dict(info or {}, Am=Am, Rm=Rm, Cm=Cm, oth=oth, J=J)

def strip_rows_ibp(paths, sl, side, X0, tau_e=1e-3, psrs=None):
    """ordinary tz box in a switch cell: IBP form with a = 0 on [X0, 2]: rows on [X0, 2 - tau_e], end_psi_bound beyond."""
    JA = 0.0; JR = 0.0; A0 = 0.0; cut = 2.0 - tau_e
    for r in sl:
        lo, hi = r[0], r[1]
        if (side > 0 and lo < 0) or (side < 0 and hi > 0): continue
        a, b = min(abs(lo), abs(hi)), max(abs(lo), abs(hi))
        if b < X0 or a >= cut: continue
        aa = max(a, X0); bb = min(b, cut)
        Am = max(abs(float(r[4].lo)), abs(float(r[4].hi))); Rm = max(abs(float(r[5].lo)), abs(float(r[5].hi)))
        if not (np.isfinite(Am) and np.isfinite(Rm)): return INF, dict(why='infinite row at %.6f' % a)
        JA += Am*math.log((2.0 - aa)/(2.0 - bb)); JR += Rm*(bb - aa)
        if a <= X0 <= b: A0 = max(A0, Am)
    js = [LS.end_psi_bound(pd, side, tau_e) for pd in paths]; js = [j for j in js if j is not None]
    if not js: return INF, dict(why='no path end')
    JA += sum(j[0] for j in js); JR += sum(j[2] for j in js)
    tau = 2.0 - X0
    Am, Rm = LS.other_side(sl, side, tau)
    oth = tau*(2.0*Am/(2.0 - tau) + tau*(Am/(2.0 - tau)**2 + Rm/(2.0 - tau)))
    if psrs is not None: oth = min(oth, other_term_direct(other_side_C(paths, psrs, side, tau), tau))
    I = _up(bk*(2.0*JA + A0 + JR + oth)*(1 + 1e-9))
    return float(I), dict(JA=JA, JR=JR, A0=A0, oth=oth)

def other_side_C(paths, psrs, side, tau):
    """max |C| over rows on side -side with |u| <= tau (C = A' + B + lam rho_d, lv_kernel formula on row enclosures)."""
    from lv_kernel import Phi_Dl, absI
    import lv_enc as L
    from r14_enc import Phi
    Cm = 0.0
    for pd, psr in zip(paths, psrs):
        for i in range(len(pd['mlo'])):
            lo, hi = float(pd['mlo'][i]), float(pd['mhi'][i])
            on = (hi <= 0) if side > 0 else (lo >= 0)
            if not on or min(abs(lo), abs(hi)) > tau: continue
            if psr[i] is None or float(pd['Lam'].lo[i]) <= 0.5 + 1e-9: return INF
            mI = IA(np.array(lo), np.array(hi)); D = pd['D'][i]; De = pd['Delta'][i]; l = pd['Lam'][i]; ps = psr[i]
            r_ = (IA.c(2.0) - absI(mI))*0.25
            a = L.Phi_l(l, D)/De; PD = L.Phi_D(l, D); ph = Phi(l, D)
            psp = (a*ps)*(-1.0) - De*r_; lp = ph/De
            Ap = psp*PD/De + ps*Phi_Dl(l, D)*lp/De - ps*PD*(1.0 - D)/(De*De)
            Cc = Ap + (ps*ph/(De*De))*(-1.0) + l*r_
            c = max(abs(float(Cc.lo)), abs(float(Cc.hi)))
            if not np.isfinite(c): return INF
            Cm = max(Cm, c)
    return Cm

def other_term_direct(Cm, tau):
    """int_{e0}^1 |other-side part of k(e) - k(e0)| de / bk <= Cm tau^2 / (2 (2 - tau))."""
    return _up(Cm*tau*tau/(2.0*(2.0 - tau)))

def Tp_switch(info, Bhi):
    """|bk A(2)| over the switch box: tz rows A(2) = 0 (psi(2) = 0, w(2), Delta(2) > 0); anchored rows A(2) = chi(2)/(2d),
    |d| = r (1 - Dlo), r = z' - 2 in [0, Bhi - 2]:  |A(2)| <= [cX r^(g-1)/(r + 2 - Xs)^g + 3 a2 r^2/(g-3)]/(2(1-Dlo))."""
    if Bhi <= 2.0: return 0.0
    if not info or 'g' not in info: return INF
    g = info['g']; Dlo = info['Dlo']; cX = info['cX']; c = 2.0 - info['Xs']; a2 = (1.0 - Dlo)**2/4.0
    rs = min(Bhi - 2.0, (g - 1.0)*c)
    v = (cX*rs**(g - 1.0)/(rs + c)**g + 3.0*a2*(Bhi - 2.0)**2/(g - 3.0))/(2.0*(1.0 - Dlo))
    return float(_up(bk*v*(1 + 1e-9)))
