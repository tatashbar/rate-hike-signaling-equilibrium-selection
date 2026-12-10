import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))  # sibling modules
import numpy as np, bandlib as bl
# sanity: gamma orbit satisfies local IC slope; kappa threshold where r'=B on gamma_hi
for (B,C,a) in [(1.6,.1,1.),(2.5,.3,3.),(1.15,.05,1.),(1.6,.1,10.),(3.,0.,.5)]:
    g=bl.G(B,C,a); r,m=bl.gamma(g,1.0)
    sel=(m>0.02)&(m<0.98); rr,mm=r[sel],m[sel]
    sl=np.gradient(rr,mm); P=B*mm-rr; Q=(1+C)*mm-rr; pred=(B*P+a*C*Q)/(P+a*Q)
    i=np.argmin(np.abs(sl[5:-5]-B))+5
    print((B,C,a),'real' if g.real else 'complex','kappa=%.6f  numeric r\'=B at z=%.6f  max slope err %.1e  r(0+)=%.4f  m range [%.3f,%.3f]'%(g.kappa,mm[i],np.max(np.abs(sl[5:-5]-pred[5:-5])/np.abs(pred[5:-5])),np.interp(0,m,r),m.min(),m.max()))
