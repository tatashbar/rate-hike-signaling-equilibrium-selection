"""Kernel enclosure without A' (integration by parts), valid for e with both X_+ = e+1 < 2 and X_- = 1-e < 2.
With u = |m| on side s (s = +1 for m > 0, -1 for m < 0), At_s(u) = A(s u), C = s dAt/du + R, R = B + lam rho_d:
  k_O(e) = -bk * sum_s [ s ( At_s(X_s)/(2-X_s) - int_0^{X_s} At_s/(2-u)^2 du ) + int_0^{X_s} R/(2-u) du ].
(The jump terms (A(0-)-A(0+))/2 cancel exactly.)  Steps from lv_kernel.kernel_anchored-like data: need A and R per step."""
import numpy as np
from r13_ia import IA, _up, _dn
import lv_enc as L
from r14_enc import Phi
from lv_kernel import absI, bk
def steps_AR(pd, psr):
    rd = lambda mI: (IA.c(2.0) - absI(mI))*0.25
    out = []
    for i in range(len(pd['mlo'])):
        if psr[i] is None: out.append(None); continue
        mI = IA(pd['mlo'][i], pd['mhi'][i]); D = pd['D'][i]; De = pd['Delta'][i]; l = pd['Lam'][i]; ps = psr[i]
        A = ps*L.Phi_D(l, D)/De; R = (ps*Phi(l, D)/(De*De))*(-1.0) + l*rd(mI)
        out.append(dict(mI=mI, H=pd['H'][i], A=A, R=R))
    return out
def side_tables(steps, side):
    rows = [s for s in steps if s is not None and (s['mI'].lo >= 0 if side > 0 else s['mI'].hi <= 0)]
    rows.sort(key=lambda s: abs(float(s['mI'].mid)))
    xs = [0.0]; Q = [IA.c(0.0)]; parts = []; acc = IA.c(0.0)
    for s in rows:
        u = absI(s['mI']); den = IA.c(2.0) - u
        f = (s['A']/(den*den))*(-float(side)) + s['R']/den      # integrand of  -s*int At/(2-u)^2 + int R/(2-u)
        full = f*s['H']; acc = acc + full
        parts.append((float(u.lo), float(u.hi), full, s['A']*float(side)/den))
        xs.append(float(u.hi)); Q.append(acc)
    return np.array(xs), Q, parts
def kO_ibp(steps, e):
    tp = side_tables(steps, +1); tn = side_tables(steps, -1); out = []
    for ev in e:
        tot = IA.c(0.0)
        for (xs, Q, parts), X in ((tp, ev + 1.0), (tn, 1.0 - ev)):
            j = np.searchsorted(xs, X, side='right') - 1; j = min(max(j, 0), len(parts)-1)
            base = Q[j]; fs = parts[j][2]
            base = base + IA(min(0.0, float(fs.lo)), max(0.0, float(fs.hi)))   # partial step
            tot = tot + base + parts[j][3]                                     # + s At(X)/(2-X), on the step holding X
        out.append(tot*(-bk))
    return out
