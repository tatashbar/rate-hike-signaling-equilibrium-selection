"""Interval enclosure of the stage kernel k_O(e) at one prior, ANCHORED rows (milestone 1b).
k_O(e) = bk { (A(0-)-A(0+))/2 - int_0^{e+1} C/(2-m) dm - int_{e-1}^0 C/(2+m) dm } (+ point mass at the anchor, separately).
C = A' + B + lam rho_d, A = psi Phi_D/Delta, B = -psi Phi/Delta^2, A' = psi' Phi_D/Delta + psi Phi_Dl lam'/Delta - psi Phi_D (1-D)/Delta^2,
psi' = -a psi - Delta rho_d, lam' = Phi/Delta. All per step on step-range enclosures (rigorous); the steps touching the anchor
(lambda enclosure containing 1/2) are left out here and reported (local analysis next)."""
import numpy as np
from r13_ia import IA, _up, _dn
import lv_enc as L
from r14_enc import Phi
bk = 0.99/0.1
def Phi_Dl(l, D): return 1.0 - 1.0/((2.0*l-1.0)*(2.0*l-1.0))
def absI(mI): return IA(np.where(mI.lo > 0, mI.lo, np.where(mI.hi < 0, -mI.hi, 0.0)), np.maximum(np.abs(mI.lo), np.abs(mI.hi)))
def kernel_anchored(pd):
    rd = lambda mI: (IA.c(2.0) - absI(mI))*0.25
    w = lambda mI, D, De, l: De*rd(mI)
    psr, psb = L.adjoint(pd, w)
    n = len(pd['mlo']); steps = []
    for i in range(n):
        if psr[i] is None: steps.append(None); continue
        mI = IA(pd['mlo'][i], pd['mhi'][i]); D = pd['D'][i]; De = pd['Delta'][i]; l = pd['Lam'][i]; ps = psr[i]
        a = L.Phi_l(l, D)/De; PD = L.Phi_D(l, D); ph = Phi(l, D); r_ = rd(mI)
        psp = (a*ps)*(-1.0) - De*r_; lp = ph/De
        A = ps*PD/De; B = (ps*ph/(De*De))*(-1.0)
        Ap = psp*PD/De + ps*Phi_Dl(l, D)*lp/De - ps*PD*(1.0 - D)/(De*De)
        Cc = Ap + B + l*r_
        steps.append(dict(mI=mI, H=pd['H'][i], A=A, C=Cc))
    return steps, psr
def Qcum(steps, side):
    """cumulative int_0^{|m|} C/(2-|m|) d|m| on one side of 0, as (breakpoints |m|, enclosure of the integral up to each)"""
    rows = [s for s in steps if s is not None and (s['mI'].lo >= 0 if side > 0 else s['mI'].hi <= 0)]
    rows.sort(key=lambda s: abs(float(s['mI'].mid)))
    acc = IA.c(0.0); xs = [0.0]; Qs = [acc]; parts = []
    for s in rows:
        am = absI(s['mI']); f = s['C']/(IA.c(2.0) - am)
        full = f*s['H']; parts.append((float(am.lo), float(am.hi), full)); acc = acc + full
        xs.append(float(am.hi)); Qs.append(acc)
    return np.array(xs), Qs, parts
def kO_enclosure(steps, e, A0m, A0p):
    xp, Qp, partp = Qcum(steps, +1); xn, Qn, partn = Qcum(steps, -1)
    out = []
    for ev in e:
        def Qat(xs, Qs, parts, t):
            j = np.searchsorted(xs, t, side='right') - 1; j = min(max(j, 0), len(Qs)-1)
            base = Qs[j]
            if j < len(parts):                      # partial step: integral in hull(0, full step)
                fs = parts[j][2]; base = base + IA(min(0.0, float(fs.lo)), max(0.0, float(fs.hi)))
            return base
        q1 = Qat(xp, Qp, partp, ev + 1.0); q2 = Qat(xn, Qn, partn, 1.0 - ev)
        out.append(((A0m - A0p)*0.5 - q1 - q2)*bk)
    return out
