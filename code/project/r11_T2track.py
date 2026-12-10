# Round 11: same as r11_T2bv but with the tracking estimate (band-width slack (lmax-lmin) replaced by 0,
# i.e. assuming Lemma Tr: outside the anchor layer lambda tracks lambda*(D(m)) with error <= Lp*TV(D)).
import sys; sys.path.insert(0,'.')
import numpy as np
import r11_T2bv as B
from fractions import Fraction as Fr
from r10_cone import run
k=0.1
orig=B.bound
def bound_tr(rho,S_psi,L_psi,U):
    tz,an=orig(rho,S_psi,L_psi,U)
    Dmin,Dmax=0.5+L_psi/2,0.5+S_psi/2
    return tz, an-k*S_psi*(B.lstar(Dmax)-B.lstar(Dmin))
B.bound=bound_tr
for f in (0.1,0.2,0.3,0.4):
    best=None
    for U in np.geomspace(1e-5,0.2,50):
        c=B.closes(0.5,f,U)
        if c is None: break
        best=(U,c)
    print('rho=0.5 f=%.1f: closes for TV/psi* up to %s'%(f,'none' if best is None else '%.3g (eps=%.2e; tz %.2e, anch %.2e)'%(best[0],best[1][0],*best[1][1])),flush=True)
