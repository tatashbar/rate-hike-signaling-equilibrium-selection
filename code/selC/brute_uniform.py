# Independent brute-force check (grid of beliefs, no interval formulas) of the uniform-prior pool profile.
import numpy as np, sys
from scipy.integrate import solve_ivp
B,C,a,z1,z2=0.5,0.3,1.0,0.25,0.35
lo,hi=-1.0,1.0; D=B-C
up=((2*D+a)+np.sqrt((2*D+a)**2-4*(1+a)*D*D))/(2*(1+a)); cp=C+up; K=a*(1-up)
L=lambda r,m,z:(B*m-r)**2+a*(z+C*m-r)**2
mp=(z1+z2)/2
A2=1+a; A1=-2*(B*mp+a*(z1+C*mp)); A0=(B*mp)**2+a*(z1+C*mp)**2-K*z1**2
rp=(-A1+np.sqrt(A1*A1-4*A2*A0))/(2*A2)
U2=L(rp,mp,z2); b1=-2*(B*z2+a*(1+C)*z2); b0=(B*z2)**2+a*((1+C)*z2)**2-U2
rb=(-b1+np.sqrt(b1*b1-4*A2*b0))/(2*A2)
f=lambda z,y:[(B*(B*z-y[0])+a*C*((1+C)*z-y[0]))/((B*z-y[0])+a*((1+C)*z-y[0]))]
sol=solve_ivp(f,[z2,hi],[rb],dense_output=True,rtol=1e-12,atol=1e-14)
zs=np.linspace(lo,hi,6001); zs=np.unique(np.r_[zs,z1,z2])
rs=cp*zs; ms=zs.copy(); inn=(zs>=z1)&(zs<=z2); rs[inn]=rp; ms[inn]=mp
upz=zs>z2; rs[upz]=sol.sol(zs[upz])[0]; U=L(rs,ms,zs)
mm=np.linspace(lo,hi,6001)
def d1_brute(r):
    g=U[:,None]-L(r,mm[None,:],zs[:,None]); W=g>=0; S=g>0
    rows=np.where(W.any(1))[0]
    if len(rows)==0: return True,None
    surv=[i for i in rows if not (S[:,W[i]].all(1)&(np.arange(len(zs))!=i)).any()]
    if not surv: return True,None
    zsv=zs[surv]; nog=(g.max(0)<=0)&(mm>=zsv.min())&(mm<=zsv.max())
    return nog.any(), (zsv.min(),zsv.max(), mm[nog][0] if nog.any() else None)
for r in np.r_[np.linspace(cp*z1,rp,12)[1:-1],np.linspace(rp,rb,12)[1:-1]]:
    ok,info=d1_brute(r); print("r %.5f deterred %s %s"%(r,ok,info))
