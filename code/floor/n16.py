# Scale-free check of J>0 on family G (uniform pools). Set z_a=-1; the dovish stretch top is r2 = k z_a, k in (u_-, B).
# For each (B,a,k): r_1(z0) = root of L(r,m1,z_a)=L(r2,z_a,z_a) with r>r2; z0 solves L(r1,m1,z0)=K z0^2; keep A4 and r1<=c z0.
import numpy as np
from scipy.optimize import brentq
from f2 import up
tot=0; neg=0; minJ=np.inf; negpairs=set()
for B in np.linspace(0.02,0.98,33):
  for a in np.exp(np.linspace(np.log(0.01),np.log(100),33)):
    c=up(B,a); K=(B-c)**2+a*(1-c)**2; um=B*B/((1+a)*c); za=-1.
    L=lambda r,m,z:(B*m-r)**2+a*(z-r)**2
    for k in np.linspace(um,B,40)[1:-1]:
        r2=k*za; U=L(r2,za,za)
        def r1of(z0):
            m=(za+z0)/2; A=1+a; b=-2*(B*m+a*za); C=(B*m)**2+a*za*za-U; d=b*b-4*A*C
            if d<0: return np.nan
            rs=[x for x in ((-b-np.sqrt(d))/(2*A),(-b+np.sqrt(d))/(2*A)) if x>r2]; return rs[0] if rs else np.nan
        E=lambda z0: L(r1of(z0),(za+z0)/2,z0)-K*z0*z0
        zs=np.linspace(za+1e-4,-1e-6,400); v=np.array([E(z) for z in zs])
        for i in np.where(np.isfinite(v[:-1])&np.isfinite(v[1:])&(np.sign(v[:-1])!=np.sign(v[1:])))[0]:
            z0=brentq(E,zs[i],zs[i+1]); r1=r1of(z0); m1=(za+z0)/2
            if r1<=c*z0 and B*(za+m1)/2<=r1<=B*(z0+m1)/2:
                J=(B-c)*z0-(B*m1-r1); tot+=1; neg+=J<0; minJ=min(minJ,J/abs(za))
                if J<0: negpairs.add((round(B,3),round(a,4)))
print('G points',tot,'with J<0:',neg,' min J (z_a=-1):',minJ)
neg_a=sorted(set(p[1] for p in negpairs)); neg_B=sorted(set(p[0] for p in negpairs))
print('pairs with some J<0:',len(negpairs),' a values:',neg_a,' B range:',neg_B[0] if neg_B else None,neg_B[-1] if neg_B else None)
