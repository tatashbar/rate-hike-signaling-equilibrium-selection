"""Through-zero (tz) rows over the set U: interval lambda path, adjoint psi and stage kernel k_O(e).

Over U the zero m0 of Delta moves: |delta Delta| <= wDe and Delta_N(m0N + t) has |.| >= |t|(1 - D_N max), so
m0(xi) lies in M0 +- dbar, dbar = wDe/(1 - Dmax).  That range is cut into sub-boxes; for each sub-box B the
enclosures below hold for every xi in U whose m0 lies in B, and the kernel over U is the hull over the sub-boxes.
Inside one sub-box the sign of Delta is known off the box from Delta_xi(m) = int_{m0}^m (1 - D_xi):
    Delta in (m - B) * (1 - Dcum)      (Dcum = hull of D_xi between B and m),
intersected with the box widening Delta_N +- wDe.
The step touching B (Delta contains 0) is handled by the local bound at m0 (PLAN_tool section 3):
on [0, T*] (t = |m - m0|),  a = Phi_l/Delta has |a| >= alpha/t with alpha = min|Phi_l| / max(1 - D), and the
backward psi equation contracts, so  |psi(t)| <= |psi(T*)| (t/T*)^alpha + W1 t^2/(alpha - 2),  W1 = max(1-D) max rho_d,
hence |A| = |psi Phi_D/Delta| <= (Phi_D max/(1 - Dmax)) (|psi(T*)| t^(alpha-1)/T*^alpha + W1 t/(alpha-2)),
|B| = |psi Phi/Delta^2| <= (|Phi| max/(1-Dmax)^2) (|psi(T*)|/T*^2 + W1/(alpha-2)).
The kernel is then the integration-by-parts form of lv_kernel2 (A continuous through m0 with A(m0) = 0)."""
import sys, os, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import r14_enc as R
from r14_enc import Phi, lamstar
from r13_ia import IA, _up, _dn
import lv_enc as L
from lv_kernel import absI, bk
INF = np.inf
STRIP_TAU = 1e-3

# path_steps: first point of a segment that starts at the m0 box is placed beyond the box (the box may be wide)
path_steps_tz = L._patch(R.Enc.path_steps, [
    ("pts=a_mid+(bb-a_mid)*fr; pts[-1]=bb",
     "a_far=(float(a.hi) if bb>a_mid else float(a.lo)) if isinstance(a,IA) else a_mid; pts=a_far+(bb-a_far)*fr; pts[-1]=bb"),
    ("fr=(np.arange(1,S+1)/S)**(g if graded else 1)",
     "fr=(1-(1-np.arange(1,S+1)/S)**3) if graded=='end' else (np.arange(1,S+1)/S)**(g if graded else 1)"),
    ("Dv.append(D); Dlv.append(Dl_)", "Dv.append(D); Dlv.append(Dl_); s._mlo.append(lo.copy()); s._mhi.append(hi.copy())")])
node_tz = L._patch(R.Enc.node, [
    ("kd=s.kind(p)", "kd=('tz' if getattr(s,'_m0over',None) is not None else s.kind(p))"),
    ("M0,sd=s.m0(p)", "M0,sd=((s._m0over,(1 if float(s._m0over.lo)>0 else -1)) if (float(s._m0over.lo)>0 or float(s._m0over.hi)<0) else s.m0(p)) if getattr(s,'_m0over',None) is not None else s.m0(p); s._M0N=M0; M0=s._m0over if getattr(s,'_m0over',None) is not None else M0; s._M0=M0; s._sd=sd"),
    ("if sd*side<0: paths.append(('tz',[(M0,0.0,True),(0.0,end,False)]))",
     "if sd*side<0: paths.append(('tz',[(M0,0.0,True),(0.0,end*0.5,False),(end*0.5,end,'end')]))"),
    ("else: paths.append(('tz',[(M0,end,True)]))",
     "else: paths.append(('tz',[(M0,0.5*(float(M0.mid)+end),True),(0.5*(float(M0.mid)+end),end,'end')]))")])

class EncTZ(L.EncR):
    path_steps = path_steps_tz
    node = node_tz
    def m0box(s, p):
        s._m0over = None; M0, sd = s.m0(p); return M0, sd
    def node_edge(s, p, S, g, B, wD):
        """tz row whose m0 box B may contain the kink m = 0: branches start at the box edges (B.hi up, B.lo down);
        the box itself is covered by the local bound (pseudo-steps in kernel_tz)."""
        s._mlo = []; s._mhi = []
        bl = float(B.lo); bh = float(B.hi)
        up_ = ('tz', [(bh, 0.5*(bh + 2.0), True), (0.5*(bh + 2.0), 2.0, 'end')]); dn_ = ('tz', [(bl, 0.5*(bl - 2.0), True), (0.5*(bl - 2.0), -2.0, 'end')])
        s._switch = bh >= 2.0 or bl <= -2.0                  # switch band: anchored rows enter as a virtual zero beyond the end
        if bh >= 2.0 and bl <= -2.0: raise ValueError('box covers both ends')
        if bh >= 2.0: dn_ = ('tz', [(bl, 0.5*(bl + 0.0), True), (0.5*bl, 0.0, False), (0.0, -1.0, False), (-1.0, -2.0, 'end')]) if bl > 0 else dn_
        if bl <= -2.0: up_ = ('tz', [(bh, 0.5*bh, True), (0.5*bh, 0.0, False), (0.0, 1.0, False), (1.0, 2.0, 'end')]) if bh < 0 else up_
        paths = [dn_] if bh >= 2.0 else ([up_] if bl <= -2.0 else [up_, dn_])
        Ds = []
        for (a, b, sd) in ((max(bl, -2.0*(1 - s.EPS/2)), min(bh, 0.0), -1), (max(bl, 0.0), min(bh, 2.0*(1 - s.EPS/2)), 1)):
            if a < b or (a == b and a != 0.0):
                ed = np.linspace(a, b, 129)        # sub-intervals: the one-box evaluation of D is far too wide
                Dv, _ = s.WGs(p, s.D1(IA(ed[:-1], ed[1:])), sd)
                Ds.append(IA(np.array([np.min(Dv.lo)]), np.array([np.max(Dv.hi)])))
        Dbox = IA(np.array(min(float(d.lo[0]) for d in Ds)), np.array(max(float(d.hi[0]) for d in Ds)))
        Dbox = IA(np.array(float(_dn(float(Dbox.lo) - wD))), np.array(float(_up(float(Dbox.hi) + wD))))
        res = [(pk,) + s.path_steps(p, segs, S, g) for (pk, segs) in paths]
        s._M0 = B; s._sd = 0
        return 'tz', Dbox, res
    def path_data_tz(s, p, S=1000, g=2, wD=0.0, wDe=0.0, B=None, edge=False):
        """B: m0 sub-box (IA) or None (= the computed solution's own box). Returns list of two path dicts (tz)."""
        s._mlo = []; s._mhi = []; s._m0over = B; Dbox = None
        if edge: kd, Dbox, res = s.node_edge(p, S, g, B, wD)
        else: kd, start, res = s.node(0, S, g, p=p)
        if kd != 'tz': raise ValueError('not tz')
        M0 = s._M0; sd = s._sd
        out = []; k = 0
        for (pk, Hl, Hh, D, Dl, dn, ID, SFl) in res:
            n = len(Hl); lo = []; hi = []; cnt = 0
            while cnt < n: lo.append(s._mlo[k]); hi.append(s._mhi[k]); cnt += len(s._mlo[k]); k += 1
            lo = np.concatenate(lo); hi = np.concatenate(hi)
            D = IA(np.maximum(_dn(D.lo - wD), 0.0), _up(D.hi + wD))
            Dl = IA(_dn(Dl.lo - wDe), _up(Dl.hi + wDe))
            # running hull of D along the path (from the box outward)
            Dcl = np.minimum.accumulate(D.lo); Dch = np.maximum.accumulate(D.hi)
            if Dbox is not None: Dcl = np.minimum(Dcl, float(Dbox.lo)); Dch = np.maximum(Dch, float(Dbox.hi))
            if np.any(Dch >= 1): raise ValueError('D >= 1')
            mI = IA(lo, hi); dist = mI - M0          # m - m0, m0 in the box
            up = float(lo[-1]) > float(M0.hi)        # path direction
            if up: dist = IA(np.maximum(dist.lo, 0.0), dist.hi)
            else: dist = IA(dist.lo, np.minimum(dist.hi, 0.0))
            Dlt = dist*IA(_dn(1.0 - Dch), _up(1.0 - Dcl))
            Dl = IA(np.maximum(Dl.lo, Dlt.lo), np.minimum(Dl.hi, Dlt.hi))
            if np.any(Dl.lo > Dl.hi): raise ValueError('empty Delta')
            if np.any((Dl.lo[1:] <= 0) & (Dl.hi[1:] >= 0)): raise ValueError('Delta sign unknown beyond the first step')
            SFl = np.zeros_like(SFl)
            Dm0 = IA(np.array([D.lo[0]]), np.array([D.hi[0]]))        # D on the first step (contains D(m0))
            if Dbox is not None:                                        # edge start: lambda in lambda*(D on box and step 0)
                Dm0 = IA(np.array([min(float(D.lo[0]), float(Dbox.lo))]), np.array([max(float(D.hi[0]), float(Dbox.hi))]))
            st0 = lamstar(Dm0)
            if Dbox is not None and getattr(s, '_switch', False): st0 = IA(np.array([0.5]), st0.hi)   # anchored rows: lambda in [1/2, lambda*max]
            s._lam = []
            st = [np.stack([v]) for v in (Hl, Hh, D.lo, D.hi, Dl.lo, Dl.hi, dn.lo, dn.hi, ID.lo, ID.hi, SFl)]
            aP, aX, mw = s.run_paths(st, np.array([float(st0.lo[0])]), np.array([float(st0.hi[0])]), np.array([not (Dbox is not None and getattr(s, '_switch', False))]))
            Lam = IA(np.array([t[0][0] for t in s._lam]), np.array([t[1][0] for t in s._lam]))
            out.append(dict(kind='tz', up=up, mlo=lo, mhi=hi, H=IA(Hl, Hh), D=D, Delta=Dl, Lam=Lam, M0=M0, Dcl=Dcl, Dch=Dch,
                            switch=bool(Dbox is not None and getattr(s, '_switch', False))))
        s._m0over = None
        return out


def _g(c, t):
    """(e^{c t}-1)/c for float c, t >= 0, with outward bounds (lo, hi); g is increasing in c and in t."""
    x = c*t
    if abs(x) < 1e-6:
        v = t*(1 + x/2 + x*x/6); return _dn(v - 1e-15*abs(v) - 1e-300), _up(v + 1e-15*abs(v) + 1e-300)
    elo, ehi = L.pad_exp(np.array(x))
    if c > 0: return _dn(float(_dn(elo - 1.0))/_up(c)), _up(float(_up(ehi - 1.0))/_dn(c))
    return _dn(float(_up(1.0 - elo))/_up(-c)) if False else _dn(float(_dn(1.0 - ehi))/_up(-c)), _up(float(_up(1.0 - elo))/_dn(-c))
def lin_step_m(y0, cI, kI, H):
    """monotone form: y(t) = e^{int c} y0 + int e^{int_s^t c} k(s) ds with int c in [clo t, chi t]; valid for any c(.) in cI."""
    clo = float(cI.lo); chi = float(cI.hi); t = float(H.hi); tl = float(H.lo)
    def at(t1, t2):      # t in [t1, t2]
        e1 = L.pad_exp(np.array(min(clo*t1, clo*t2))); e2 = L.pad_exp(np.array(max(chi*t1, chi*t2)))
        E = IA(np.array(float(min(e1[0], 1.0) if t1 == 0 else e1[0])), np.array(float(max(e2[1], 1.0) if t1 == 0 else e2[1])))
        g1 = _g(clo, t1)[0]; g2 = _g(chi, t2)[1]
        G = IA(np.array(max(g1, 0.0)), np.array(g2))
        return E*y0 + G*kI
    return at(tl, t), at(0.0, t).hull(y0)
def lin_step_best(y0, cI, kI, H):
    a1, r1 = L.lin_step(y0, cI, kI, H); a2, r2 = lin_step_m(y0, cI, kI, H)
    def cap(u, v):
        lo = np.maximum(u.lo, v.lo); hi = np.minimum(u.hi, v.hi)
        if np.any(~np.isfinite(u.lo)) or np.any(~np.isfinite(u.hi)): return v
        return IA(lo, hi)
    return cap(a1, a2), cap(r1, r2)

def rd(mI): return (IA.c(2.0) - absI(mI))*0.25

def adjoint_tz(pd, Tstar=0.02):
    """psi along a tz path, from the far end back; the step touching m0 by the local bound. Also returns the local
    constants (for A and B on step 0)."""
    n = len(pd['mlo']); D = pd['D']; De = pd['Delta']; Lam = pd['Lam']
    psr = [None]*n; psb = [None]*n; y = IA.c(0.0)
    sigma = 1.0 if pd['up'] else -1.0
    far = np.abs(np.where(pd['up'], pd['mhi'] - float(pd['M0'].lo), float(pd['M0'].hi) - pd['mlo']))
    if pd.get('switch'): Tstar = max(Tstar, 2.0*float(far[0]) + 0.02)
    for i in range(n-1, 0, -1):
        if float(Lam.lo[i]) <= 0.5 + 1e-9:           # switch band: lambda may still be at 1/2; local cap only
            psr[i] = IA(-INF, INF); psb[i] = IA(-INF, INF); y = psb[i]; continue
        a = L.Phi_l(Lam[i], D[i])/De[i]; mI = IA(pd['mlo'][i], pd['mhi'][i]); w = De[i]*rd(mI)
        yend, yr = lin_step_best(y, a*sigma, w*sigma, pd['H'][i])
        psr[i] = yr; psb[i] = yend; y = yend
    # local region [0, T*]: steps 0..j with far end within Tstar of the box
    j = int(np.searchsorted(far, Tstar)); j = max(min(j, n-1), 1)
    Ts = float(_dn(np.abs(np.where(pd['up'], pd['mhi'][j-1] - float(pd['M0'].hi), float(pd['M0'].lo) - pd['mlo'][j-1]))))
    # psi at distance T* (= start side of step j): psb[j]; T* taken as the smallest possible distance (bound is monotone)
    psiT = psb[j]; P = max(abs(float(psiT.lo)), abs(float(psiT.hi)))
    Dlo = float(pd['Dcl'][j]); Dhi = float(pd['Dch'][j])
    LamH = IA(np.array(float(Lam.lo[:j+1].min())), np.array(float(Lam.hi[:j+1].max())))
    DH = IA(np.array(Dlo), np.array(Dhi))
    LamT = IA(np.array(float(LamH.hi)), np.array(float(LamH.hi)))     # |Phi_l| = D/w^2 + 1 - D is decreasing in lambda > 1/2
    Pl = L.Phi_l(LamT, DH)
    if float(LamH.lo) > 0.5 + 1e-9: PD = L.Phi_D(LamH, DH); Ph = Phi(LamH, DH)
    else: PD = IA(np.array(-INF), np.array(INF)); Ph = PD
    alpha = float(_dn(min(abs(float(Pl.lo)), abs(float(Pl.hi))) / _up(1.0 - Dlo)))
    if not (float(Pl.hi) < 0 and alpha > 2.5): raise ValueError('local m0 bound: alpha %.3f' % alpha)
    rdmax = float(rd(IA(pd['mlo'][:j+1].min(), pd['mhi'][:j+1].max())).hi)
    W1 = _up(_up(1.0 - Dlo)*rdmax)
    dmin = float(_dn(1.0 - Dhi))
    PDm = max(abs(float(PD.lo)), abs(float(PD.hi))); Phm = max(abs(float(Ph.lo)), abs(float(Ph.hi)))
    t0 = float(_up(far[0]))                      # t <= far end distance of step 0 from the box
    if t0 > Ts: raise ValueError('step 0 longer than T*')
    psi0 = _up(P*(t0/Ts)**alpha + W1*t0*t0/(alpha - 2.0)); psi0 = _up(psi0*(1 + 1e-9))
    Abound = _up(PDm/dmin*(P*t0**(alpha-1)/Ts**alpha + W1*t0/(alpha - 2.0))*(1 + 1e-9))
    Bbound = _up(Phm/(dmin*dmin)*(P/(Ts*Ts) + W1/(alpha - 2.0))*(1 + 1e-9))
    psr[0] = IA(-psi0, psi0); psb[0] = IA(-psi0, psi0)
    tI = far[:j]                                  # max distance from m0 to the far end of steps 0..j-1 (all <= T')
    def _pm(I): return max(abs(float(I.lo)), abs(float(I.hi)))
    def _sf(i, F): return INF if float(Lam.lo[i]) <= 0.5 + 1e-9 else _pm(F(IA(np.array(float(Lam.lo[i])), np.array(float(Lam.hi[i]))), DH))
    PDi = [_sf(i, L.Phi_D) for i in range(j)]
    Phi_i = [_sf(i, Phi) for i in range(j)]
    Ai = np.array([_up(PDi[i]/dmin*(P*tI[i]**(alpha-1)/Ts**alpha + W1*tI[i]/(alpha - 2.0))*(1 + 1e-9)) for i in range(j)])
    Bi = np.array([_up(Phi_i[i]/(dmin*dmin)*(P/(Ts*Ts) + W1/(alpha - 2.0))*(1 + 1e-9)) for i in range(j)])
    psi_i = np.array([_up((P*(ti/Ts)**alpha + W1*ti*ti/(alpha - 2.0))*(1 + 1e-9)) for ti in tI])
    for i in range(1, j):
        psr[i] = IA(np.maximum(psr[i].lo, -psi_i[i]), np.minimum(psr[i].hi, psi_i[i]))
    Abound = min(Abound, Ai[0]) if j > 0 else Abound; Bbound = min(Bbound, Bi[0]) if j > 0 else Bbound
    loc = dict(alpha=alpha, Ts=Ts, W1=W1, Abound=Abound, Bbound=Bbound, t0=t0, P=P, j=j, Ai=Ai, Bi=Bi, Dlo=Dlo, Dhi=Dhi, dmin=dmin, far0=float(far[0]), M0=(float(pd['M0'].lo), float(pd['M0'].hi)))
    return psr, psb, loc

def steps_AR_tz(pd, psr, loc):
    out = []
    for i in range(len(pd['mlo'])):
        mI = IA(pd['mlo'][i], pd['mhi'][i]); D = pd['D'][i]; De = pd['Delta'][i]; l = pd['Lam'][i]; ps = psr[i]
        if i == 0:
            A = IA(-loc['Abound'], loc['Abound']); R = IA(-loc['Bbound'], loc['Bbound']) + l*rd(mI)
        elif float(l.lo) <= 0.5 + 1e-9:
            A = IA(np.array(-INF), np.array(INF)); R = A
        else:
            A = ps*L.Phi_D(l, D)/De; Bq = (ps*Phi(l, D)/(De*De))*(-1.0)
            if i < loc['j']:                      # local bounds at m0 (valid for t <= T')
                a_ = loc['Ai'][i]; b_ = loc['Bi'][i]
                A = IA(np.maximum(A.lo, -a_), np.minimum(A.hi, a_)); Bq = IA(np.maximum(Bq.lo, -b_), np.minimum(Bq.hi, b_))
            R = Bq + l*rd(mI)
        out.append((float(mI.lo), float(mI.hi), float(pd['H'].lo[i]), float(pd['H'].hi[i]), A, R))
    return out

def kO_ibp_general(steplist, e):
    """steplist: (mlo, mhi, Hlo, Hhi, A, R) over all branches. Robust cumulative sums (no contiguity assumed).
    k_O(e) = -bk sum_s [ s At_s(X_s)/(2-X_s) + int_0^{X_s} ( -s At_s/(2-u)^2 + R/(2-u) ) du ],  u = |m| on side s."""
    out = []
    sides = {}
    for sgn in (+1, -1):
        rows = [r for r in steplist if (r[0] >= 0 if sgn > 0 else r[1] <= 0)]
        ulo = np.array([min(abs(r[0]), abs(r[1])) for r in rows]); uhi = np.array([max(abs(r[0]), abs(r[1])) for r in rows])
        u = IA(ulo, uhi); den = IA.c(2.0) - u
        Aa = IA(np.array([float(r[4].lo) for r in rows]), np.array([float(r[4].hi) for r in rows]))
        Ra = IA(np.array([float(r[5].lo) for r in rows]), np.array([float(r[5].hi) for r in rows]))
        H = IA(np.array([r[2] for r in rows]), np.array([r[3] for r in rows]))
        f = ((Aa/(den*den))*(-float(sgn)) + Ra/den)*H
        pt = Aa*float(sgn)/den
        o = np.argsort(uhi); cl = np.concatenate([[0.0], np.cumsum(f.lo[o])]); ch = np.concatenate([[0.0], np.cumsum(f.hi[o])])
        pad = np.concatenate([[0.0], np.cumsum(np.abs(f.lo[o]) + np.abs(f.hi[o]))])*(len(rows) + 2)*2.3e-16
        sides[sgn] = (ulo, uhi[o], cl - pad, ch + pad, f, pt, ulo, uhi)
    for ev in e:
        tot_lo = 0.0; tot_hi = 0.0
        for sgn, X in ((+1, ev + 1.0), (-1, 1.0 - ev)):
            _, uhs, cl, ch, f, pt, ulo, uhi = sides[sgn]
            nfull = int(np.searchsorted(uhs, X, side='right'))
            lo_ = cl[nfull]; hi_ = ch[nfull]
            part = (ulo < X) & (uhi > X)
            lo_ += float(np.minimum(f.lo[part], 0.0).sum()); hi_ += float(np.maximum(f.hi[part], 0.0).sum())
            cont = (ulo <= X) & (uhi >= X)
            if not np.any(cont): raise ValueError('no step holds X')
            lo_ += float(pt.lo[cont].min()); hi_ += float(pt.hi[cont].max())
            tot_lo += lo_; tot_hi += hi_
        k = IA(np.array(_dn(tot_lo - 1e-14*abs(tot_lo))), np.array(_up(tot_hi + 1e-14*abs(tot_hi))))*(-bk)
        out.append(k)
    return out

def box_pseudo_steps(paths, locs, B):
    """the m0 box itself (edge start): |A| <= max_branch Ai[0] (t <= far[0] >= |B|), |B-term| <= Bbound, lambda in the
    invariant region of the first steps, rho_d <= 1/2; length of each part in [0, width]."""
    Ab = max(float(l['Ai'][0]) for l in locs); Bb = max(float(l['Bbound']) for l in locs)
    lam = IA(np.array(min(float(pd['Lam'].lo[0]) for pd in paths)), np.array(max(float(pd['Lam'].hi[0]) for pd in paths)))
    out = []
    for (a, b) in ((float(B.lo), min(float(B.hi), 0.0)), (max(float(B.lo), 0.0), float(B.hi))):
        if b > a:
            R = IA(np.array(-Bb), np.array(Bb)) + lam*IA(np.array(0.0), np.array(0.5))
            out.append((a, b, 0.0, float(_up(b - a)), IA(np.array(-Ab), np.array(Ab)), R))
    return out

def kernel_tz(E, p, S, wD, wDe, B=None, e=None, edge=False, ecells=False):
    paths = E.path_data_tz(IA.c(np.array(p)), S=S, wD=wD, wDe=wDe, B=B, edge=edge)
    sl = []; locs = []
    for pd in paths:
        psr, psb, loc = adjoint_tz(pd); locs.append(loc); sl += steps_AR_tz(pd, psr, loc)
    if edge and not paths[0].get('switch'): sl += box_pseudo_steps(paths, locs, B)
    try:
        import lv_strip as LS
        locs[0]['strips'] = LS.strips_tz(paths, sl, STRIP_TAU)
    except Exception as ex: locs[0]['strips'] = {+1: INF, -1: INF}; locs[0]['strip_err'] = repr(ex)
    if ecells is True: return kO_cells_tz(sl, e), locs
    if ecells is not False: return (kO_ibp_general(sl, e), kO_cells_tz(sl, ecells)), locs     # ecells = edges: both
    return kO_ibp_general(sl, e), locs

def side_arrays(rows, sgn, Akey=4, sub=None):
    """per-side arrays for the IBP kernel: u ranges, step integrals f of (-s A/(2-u)^2 + R/(2-u)) (or with A replaced by
    A - a when sub is given as the Adev column), point terms s A/(2-u)."""
    ulo = np.array([min(abs(r[0]), abs(r[1])) for r in rows]); uhi = np.array([max(abs(r[0]), abs(r[1])) for r in rows])
    u = IA(ulo, uhi); den = IA.c(2.0) - u
    Aa = IA(np.array([float(r[Akey].lo) for r in rows]), np.array([float(r[Akey].hi) for r in rows]))
    Ra = IA(np.array([float(r[5].lo) for r in rows]), np.array([float(r[5].hi) for r in rows]))
    H = IA(np.array([r[2] for r in rows]), np.array([r[3] for r in rows]))
    f = ((Aa/(den*den))*(-float(sgn)) + Ra/den)*H
    pt = Aa*float(sgn)/den
    o = np.argsort(uhi)
    cl = np.concatenate([[0.0], np.cumsum(f.lo[o])]); ch = np.concatenate([[0.0], np.cumsum(f.hi[o])])
    pad = np.concatenate([[0.0], np.cumsum(np.abs(f.lo[o]) + np.abs(f.hi[o]))])*(len(rows) + 2)*2.3e-16
    return dict(ulo=ulo, uhi=uhi, uhs=uhi[o], cl=cl - pad, ch=ch + pad, f=f, pt=pt)

def side_eval_cell(sa, X1, X2):
    """enclosure (lo, hi) of  s At(X)/(2-X) + int_0^X (...)  over all X in [X1, X2]."""
    n = int(np.searchsorted(sa['uhs'], X1, side='right')); lo = sa['cl'][n]; hi = sa['ch'][n]
    part = (sa['ulo'] < X2) & (sa['uhi'] > X1)
    lo += float(np.minimum(sa['f'].lo[part], 0.0).sum()); hi += float(np.maximum(sa['f'].hi[part], 0.0).sum())
    cont = (sa['ulo'] <= X2) & (sa['uhi'] >= X1)
    if not np.any(cont): raise ValueError('no step meets [%.6f, %.6f]' % (X1, X2))
    lo += float(sa['pt'].lo[cont].min()); hi += float(sa['pt'].hi[cont].max())
    return lo, hi

def kO_cells_tz(steplist, edges):
    """k_O enclosure over each e-cell [edges[i], edges[i+1]] (rigorous in e)."""
    sp = side_arrays([r for r in steplist if r[0] >= 0], +1); sn = side_arrays([r for r in steplist if r[1] <= 0], -1)
    lo = np.empty(len(edges)-1); hi = np.empty(len(edges)-1)
    for i in range(len(edges)-1):
        e1, e2 = edges[i], edges[i+1]
        a1, b1 = side_eval_cell(sp, e1 + 1.0, e2 + 1.0); a2, b2 = side_eval_cell(sn, 1.0 - e2, 1.0 - e1)
        t_lo = a1 + a2; t_hi = b1 + b2
        v1 = -bk*(t_hi + 1e-13*abs(t_hi) + 1e-300); v2 = -bk*(t_lo - 1e-13*abs(t_lo) - 1e-300)
        lo[i] = v1 - 1e-14*abs(v1); hi[i] = v2 + 1e-14*abs(v2)
    return lo, hi
