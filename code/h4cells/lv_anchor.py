"""Anchored rows, the anchor end included: the adjoint in the regular variable chi = psi/w, w = 2 lambda - 1.

Identities (checked in float):  Phi_l + 2 Phi/w = -(1 + 2(1-D) w)/w,   w Phi_D = (1 + w^2)/2,
                                w Phi = (D(1-w) - (1-D) w (1+w))/2.
With w'/w = 2 Phi/(w Delta):  chi' = -b chi - f,  b = -(1 + 2(1-D) w)/(w Delta),  f = Delta rho_d / w,
and  A = psi Phi_D/Delta = chi (1+w^2)/(2 Delta),  B = -psi Phi/Delta^2 = -chi (D(1-w) - (1-D)w(1+w))/(2 Delta^2):
no singular factor anywhere; only b ~ t^(-1/2) at the anchor (t = |m - m_a|), which is integrable.
Near the anchor (lambda(m_a) = 1/2): z = w^2 has dz/dt = (2/|Delta|)(D(1-w) - (1-D)w(1+w)), so
   kap_lo t <= w^2 <= kap_hi t,  kap_lo = 2(D_lo(1-wmax) - (1-D_lo) wmax(1+wmax))/|Delta|_hi,  kap_hi = 2 D_hi/|Delta|_lo,
|int_{t1}^{t2} b| <= 2 c_b (sqrt t2 - sqrt t1)/sqrt(kap_lo), c_b = (1 + 2(1-D_lo) wmax)/|Delta|_lo,  |f| <= |Delta|_hi sqrt(t)/(4 sqrt kap_lo).
|A(t) - A(m_a)| <= K1 sqrt t + K2 t  (see anchor_consts).  Kernel: integration by parts with A - A(m_a) on the anchor side."""
import sys, os, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from r14_enc import Phi
from r13_ia import IA, _up, _dn
import lv_enc as L, lv_tz as T
from lv_kernel import absI, bk

def rd(mI): return (IA.c(2.0) - absI(mI))*0.25

def chi_adjoint(pd, EPS=1e-10):
    n = len(pd['mlo']); D = pd['D']; De = pd['Delta']; Lam = pd['Lam']
    m_a = 2.0 if pd['kind'] == 'an' and float(pd['mlo'][0] + pd['mhi'][0]) > 0 else -2.0
    sigma = -1.0 if m_a > 0 else 1.0                    # path direction in m (away from the anchor)
    tlo = np.abs(np.where(m_a > 0, m_a - pd['mhi'], pd['mlo'] - m_a)); thi = np.abs(np.where(m_a > 0, m_a - pd['mlo'], pd['mhi'] - m_a))
    tlo = _dn(np.maximum(tlo, 0.0)); thi = _up(thi)
    W = Lam*2.0 - 1.0
    # local region: steps 0..j-1 where w may vanish; take j = first step with w.lo > 0.05 (at least 1)
    j = int(np.argmax(W.lo > 0.05)); j = max(j, 1)
    wmax = float(W.hi[:j].max()); Dlo = float(D.lo[:j].min()); Dhi = float(D.hi[:j].max())
    aDe = absI(IA(De.lo[:j], De.hi[:j])); dlo = float(aDe.lo.min()); dhi = float(aDe.hi.max())
    dlo = float(_dn(dlo - EPS)); dhi = float(_up(dhi + EPS))          # also covers the tail [0, EPS]
    br = _dn(_dn(Dlo*_dn(1.0 - wmax)) - _up((1.0 - Dlo)*wmax*(1.0 + wmax)))
    if br <= 0: raise ValueError('anchor: bracket <= 0 (wmax %.3f)' % wmax)
    kap_lo = _dn(2.0*br/dhi); kap_hi = _up(2.0*Dhi/dlo); skl = math.sqrt(kap_lo)*(1 - 1e-15)
    c_b = _up((1.0 + 2.0*(1.0 - Dlo)*wmax)/dlo)
    sgn_De = 1.0 if float(De.lo[0]) > 0 else -1.0
    chr_ = [None]*n; chb = [None]*n; y = IA.c(0.0)
    for i in range(n-1, -1, -1):
        mI = IA(pd['mlo'][i], pd['mhi'][i]); Di = D[i]; Dei = De[i]; Wi = W[i]
        if i >= j:
            b = ((IA.c(1.0) + (1.0 - Di)*Wi*2.0)/(Wi*Dei))*(-1.0); f = Dei*rd(mI)/Wi
            yend, yr = T.lin_step_best(y, b*sigma, f*sigma, pd['H'][i])
        else:
            I = _up(2.0*c_b*_up(math.sqrt(thi[i]) - math.sqrt(tlo[i]))/skl)
            E = IA(np.array(float(L.pad_exp(np.array(-I))[0])), np.array(float(L.pad_exp(np.array(I))[1])))
            fm = _up(dhi*math.sqrt(thi[i])/(4.0*skl)); fI = IA(np.array(0.0), np.array(fm)) if sgn_De > 0 else IA(np.array(-fm), np.array(0.0))
            kI = fI*sigma; G = IA(np.array(0.0), np.array(float(pd['H'].hi[i])))
            yend = E*y + G*(kI*E); yr = yend.hull(y)
        chr_[i] = yr; chb[i] = yend; y = yend
    # tail [0, t_start]: chi(0)
    t0 = float(tlo[0]); I = _up(2.0*c_b*math.sqrt(t0)/skl)
    E = IA(np.array(float(L.pad_exp(np.array(-I))[0])), np.array(float(L.pad_exp(np.array(I))[1])))
    fm = _up(dhi*math.sqrt(t0)/(4.0*skl)); chi0 = E*y + IA(np.array(-fm*t0), np.array(fm*t0))*E
    Da = IA(np.array(float(_dn(De.lo[0] - EPS))), np.array(float(_up(De.hi[0] + EPS))))
    a_val = chi0/(Da*2.0)
    # K1, K2 for |A(t) - A(m_a)| on [0, T], T = thi[j-1]
    Tl = float(thi[j-1])
    chmax = max(max(abs(float(chr_[i].lo)), abs(float(chr_[i].hi))) for i in range(j)); chmax = max(chmax, abs(float(chi0.lo)), abs(float(chi0.hi)))
    c0m = max(abs(float(chi0.lo)), abs(float(chi0.hi)))
    # |chi(t)-chi(0)| <= chmax 2 c_b sqrt t/sqrt kap + dhi t^{3/2}/(6 sqrt kap);  (1+w^2)/(2|Delta|) <= (1 + kap_hi T)/(2 dlo)
    fac = _up((1.0 + kap_hi*Tl)/(2.0*dlo))
    K1 = _up(chmax*2.0*c_b/skl*fac)
    K2a = _up(dhi*math.sqrt(Tl)/(6.0*skl)*fac)
    da_lo = float(absI(Da).lo); K2b = _up(c0m*(da_lo*kap_hi + 1.0)/(2.0*dlo*da_lo))     # |(1+w^2)/(2 Delta) - 1/(2 Delta_a)| <= t (|Delta_a| kap_hi + 1)/(2 |Delta| |Delta_a|)
    loc = dict(j=j, T=Tl, wmax=wmax, kap_lo=kap_lo, kap_hi=kap_hi, c_b=c_b, K1=K1, K2=_up(K2a + K2b), chi0=chi0, a=a_val, m_a=m_a, tlo=tlo, thi=thi)
    return chr_, chb, loc

def steps_AR_an(pd, chr_, loc):
    """per step (mlo, mhi, Hlo, Hhi, A, R, Adev) with Adev = enclosure of A - A(m_a) (capped near the anchor)."""
    out = []; a = loc['a']
    for i in range(len(pd['mlo'])):
        mI = IA(pd['mlo'][i], pd['mhi'][i]); D = pd['D'][i]; De = pd['Delta'][i]; w = pd['Lam'][i]*2.0 - 1.0; ch = chr_[i]
        A = ch*(IA.c(1.0) + w*w)/(De*2.0)
        R = (ch*(D*(IA.c(1.0) - w) - (1.0 - D)*w*(IA.c(1.0) + w))/(De*De*2.0))*(-1.0) + pd['Lam'][i]*rd(mI)
        Ad = A - a
        if loc['thi'][i] <= loc['T']:
            c = _up(loc['K1']*math.sqrt(loc['thi'][i]) + loc['K2']*loc['thi'][i])
            Ad = IA(np.maximum(Ad.lo, -c), np.minimum(Ad.hi, c))
        out.append((float(mI.lo), float(mI.hi), float(pd['H'].lo[i]), float(pd['H'].hi[i]), A, R, Ad))
    return out

def kO_anchor(steplist, e, loc, Tk=0.2):
    """k_O(e) for an anchored row. For X on the anchor side within Tk of the anchor, subtract a = A(m_a) there
    (k = bk{ (a_- - a_+)/2 - sum_s [ s((At_s(X)-a_s)/(2-X) - int (At_s-a_s)/(2-u)^2) + int R/(2-u) ] });
    otherwise a = 0 (lv_kernel2 form)."""
    sa = 1 if loc['m_a'] > 0 else -1; a = loc['a']
    base = [r[:6] for r in steplist]
    k0 = T.kO_ibp_general(base, e)                    # a = 0 everywhere
    # anchor-side version with a subtracted
    rows = [r for r in steplist if (r[0] >= 0 if sa > 0 else r[1] <= 0)]
    ulo = np.array([min(abs(r[0]), abs(r[1])) for r in rows]); uhi = np.array([max(abs(r[0]), abs(r[1])) for r in rows])
    u = IA(ulo, uhi); den = IA.c(2.0) - u
    Ad = IA(np.array([float(r[6].lo) for r in rows]), np.array([float(r[6].hi) for r in rows]))
    Aa = IA(np.array([float(r[4].lo) for r in rows]), np.array([float(r[4].hi) for r in rows]))
    H = IA(np.array([r[2] for r in rows]), np.array([r[3] for r in rows]))
    # difference between the a-version and the a=0 version on the anchor side, as a function of X:
    #   -s[(At(X)-a)/(2-X) - At(X)/(2-X)] + s int_0^X a/(2-u)^2 = s a/(2-X) + s a (1/(2-X) - 1/2) ... computed directly instead:
    out = []
    o = np.argsort(uhi)
    fA = ((Ad/(den*den))*(-float(sa)))*H
    cl = np.concatenate([[0.0], np.cumsum(fA.lo[o])]); ch = np.concatenate([[0.0], np.cumsum(fA.hi[o])])
    pad = np.concatenate([[0.0], np.cumsum(np.abs(fA.lo[o]) + np.abs(fA.hi[o]))])*(len(rows) + 2)*2.3e-16
    uhs = uhi[o]
    # the R part and the far-side part: take them from a run of kO_ibp_general with A set to 0 on the anchor side
    zero = IA(np.array(0.0), np.array(0.0))
    base0 = [(r[0], r[1], r[2], r[3], (zero if (r[0] >= 0 if sa > 0 else r[1] <= 0) else r[4]), r[5]) for r in steplist]
    kR = T.kO_ibp_general(base0, e)
    for idx, ev in enumerate(e):
        X = ev + 1.0 if sa > 0 else 1.0 - ev
        if X < 2.0 - Tk: out.append(k0[idx]); continue
        nfull = int(np.searchsorted(uhs, X, side='right')); lo_ = cl[nfull] - pad[nfull]; hi_ = ch[nfull] + pad[nfull]
        part = (ulo < X) & (uhi > X)
        lo_ += float(np.minimum(fA.lo[part], 0.0).sum()); hi_ += float(np.maximum(fA.hi[part], 0.0).sum())
        cont = (ulo <= X) & (uhi >= X)
        pt = (Ad*float(sa))/den
        lo_ += float(pt.lo[cont].min()); hi_ += float(pt.hi[cont].max())
        # constant: (a_- - a_+)/2 = -sa*a/2
        anch = IA(np.array(_dn(lo_)), np.array(_up(hi_)))*(-bk) + a*(-0.5*sa*bk)
        out.append(kR[idx] + anch)
    return out

def kO_anchor_cells(steplist, edges, loc, Tk=0.2):
    """k_O enclosure over each e-cell (rigorous in e). On a cell whose anchor-side X range lies in [2 - Tk, 2) the
    a-subtracted form is used (anchor side with A - a, constant -s_a a bk/2), otherwise the a = 0 form."""
    sa = 1 if loc['m_a'] > 0 else -1; a = loc['a']
    pos = [r for r in steplist if r[0] >= 0]; neg = [r for r in steplist if r[1] <= 0]
    s0 = {+1: T.side_arrays(pos, +1), -1: T.side_arrays(neg, -1)}
    sA = T.side_arrays(pos if sa > 0 else neg, sa, Akey=6)
    cst = a*(-0.5*sa*bk)
    lo = np.empty(len(edges)-1); hi = np.empty(len(edges)-1)
    for i in range(len(edges)-1):
        e1, e2 = edges[i], edges[i+1]
        Xr = {+1: (e1 + 1.0, e2 + 1.0), -1: (1.0 - e2, 1.0 - e1)}
        useA = Xr[sa][0] >= 2.0 - Tk
        t_lo = 0.0; t_hi = 0.0
        for sg in (+1, -1):
            l_, h_ = T.side_eval_cell(sA if (useA and sg == sa) else s0[sg], *Xr[sg]); t_lo += l_; t_hi += h_
        v1 = -bk*(t_hi + 1e-13*abs(t_hi) + 1e-300); v2 = -bk*(t_lo - 1e-13*abs(t_lo) - 1e-300)
        if useA: v1 = v1 + float(cst.lo); v2 = v2 + float(cst.hi)
        lo[i] = v1 - 1e-14*abs(v1); hi[i] = v2 + 1e-14*abs(v2)
    return lo, hi

def kernel_an(E, p, S, wD, wDe, e):
    kd, paths = E.path_data(IA.c(np.array(p)), S=S, wD=wD, wDe=wDe)
    pd = paths[0]
    chr_, chb, loc = chi_adjoint(pd)
    sl = steps_AR_an(pd, chr_, loc)
    return kO_anchor(sl, e, loc), loc, kd

def path_data_an(E, p, S, wD, wDe, dbox=None, g=2):
    """anchored path over U (and a prior cell), with Delta(m_a) restricted to dbox (IA) when given:
    Delta(m) = Delta(m_a) + sg * t * (1 - Dbar), t = |m - m_a|, sg = +1 (m_a = -2) or -1 (m_a = +2), Dbar = hull of D on the way."""
    kd, paths = E.path_data(p, S=S, g=g, wD=wD, wDe=wDe) if dbox is None else (None, None)
    if dbox is None: return kd, paths
    # rebuild with the restricted anchor value: run the unwidened step geometry, then widen and intersect
    E._mlo = []; E._mhi = []
    kd, start, res = E.node(0, S, g, p=p)
    (pk, Hl, Hh, D, Dl, dn, ID, SFl) = res[0]
    lo = np.concatenate(E._mlo); hi = np.concatenate(E._mhi)
    m_a = 2.0 if kd == 'hi' else -2.0; sg = -1.0 if m_a > 0 else 1.0
    D = IA(np.maximum(_dn(D.lo - wD), 0.0), _up(D.hi + wD)); Dl = IA(_dn(Dl.lo - wDe), _up(Dl.hi + wDe))
    Dcl = np.minimum.accumulate(D.lo); Dch = np.maximum.accumulate(D.hi)
    t = IA(np.abs(np.where(m_a > 0, m_a - hi, lo - m_a)), np.abs(np.where(m_a > 0, m_a - lo, hi - m_a)))
    Dlt = dbox + t*IA(_dn(1.0 - Dch), _up(1.0 - Dcl))*sg
    Dl = IA(np.maximum(Dl.lo, Dlt.lo), np.minimum(Dl.hi, Dlt.hi))
    if np.any(Dl.lo > Dl.hi): raise ValueError('empty Delta')
    if np.any((Dl.lo <= 0) & (Dl.hi >= 0)): raise ValueError('Delta sign lost')
    dmin = float(_dn(absI(dbox).lo - E.EPS))
    if dmin <= 0: raise ValueError('anchor Delta')
    st0 = IA(np.array([0.5]), np.array([_up(0.5 + _up(np.sqrt(_up(E.EPS/dmin))))]))
    SFl = np.zeros_like(SFl); E._lam = []
    st = [np.stack([v]) for v in (Hl, Hh, D.lo, D.hi, Dl.lo, Dl.hi, dn.lo, dn.hi, ID.lo, ID.hi, SFl)]
    E.run_paths(st, np.array([float(st0.lo[0])]), np.array([float(st0.hi[0])]), np.array([False]))
    Lam = IA(np.array([q[0][0] for q in E._lam]), np.array([q[1][0] for q in E._lam]))
    return kd, [dict(kind='an', mlo=lo, mhi=hi, H=IA(Hl, Hh), D=D, Delta=Dl, Lam=Lam, start=st0)]

def kernel_an_box(E, p, S, wD, wDe, dbox, e, edges=None):
    kd, paths = path_data_an(E, p, S, wD, wDe, dbox)
    pd = paths[0]; chr_, chb, loc = chi_adjoint(pd); sl = steps_AR_an(pd, chr_, loc)
    import lv_strip as LS
    loc['strips'] = LS.strips_an(pd, sl, loc, T.STRIP_TAU)
    if edges is not None: return (kO_anchor(sl, e, loc), kO_anchor_cells(sl, edges, loc)), loc, kd
    return kO_anchor(sl, e, loc), loc, kd
