# Pool [z1,z2] at rp between an L- segment (below) and a Riley branch starting at r2=FI(z2) (above). C=0, uniform on [-1,1].
import numpy as np
from scipy.optimize import brentq
from scipy.integrate import solve_ivp
B,a=0.5,1.0
km=((2*B+a)-np.sqrt(a*a+4*a*B*(1-B)))/(2*B); ks=B*(1+a)/(B+a)
L=lambda r,m,z:(B*m-r)**2+a*(z-r)**2
FI=lambda z:(B+a)*z/(1+a)
print("k- =",km," k_start =",ks)
def rp_of(z1,z2):
    mp=(z1+z2)/2; r1=B*z1/km; U1=L(r1,z1,z1)
    A2=1+a; B2=-2*(B*mp+a*z1); C2=(B*mp)**2+a*z1**2-U1; d=B2*B2-4*A2*C2
    if d<0: return []
    return [x for x in [(-B2+np.sqrt(d))/(2*A2),(-B2-np.sqrt(d))/(2*A2)] if x>r1+1e-12]
def F(z2,z1,which):
    rps=rp_of(z1,z2)
    if len(rps)<=which: return np.nan
    rp=rps[which]; mp=(z1+z2)/2
    return L(rp,mp,z2)-L(FI(z2),z2,z2)
sols=[]
for z1 in np.linspace(0.02,0.9,45):
    for which in (0,1):
        zz=np.linspace(z1+1e-4,1.0,4000); v=np.array([F(z,z1,which) for z in zz])
        for i in range(len(zz)-1):
            if np.isfinite(v[i]) and np.isfinite(v[i+1]) and v[i]*v[i+1]<0:
                z2=brentq(F,zz[i],zz[i+1],args=(z1,which)); rp=rp_of(z1,z2)[which]; mp=(z1+z2)/2
                conds=dict(rp_gt_FI_ok = FI(z2)>rp, gap_z2 = rp<=B*(z2+mp)/2+1e-12, gap_z1 = rp>=B*(z1+mp)/2-1e-12)
                sols.append((round(z1,3),round(z2,4),round(rp,4),conds))
print(len(sols)); [print(s) for s in sols[:25]]
