# Independent random test of the two-sided jump lemma (a),(b): any type zbar, any m0<m1, D>0.
import numpy as np
rng=np.random.default_rng(20261209)
N=2_000_000
B=rng.uniform(0.2,5,N); C=rng.uniform(-0.5,2,N); a=rng.uniform(0.01,5,N); D=B-C
ok=D>0.01
zb=rng.uniform(-2,2,N); m0=rng.uniform(-2,2,N); m1=m0+rng.uniform(1e-3,2,N); r0=rng.uniform(-6,6,N)
L=lambda r,m:(B*m-r)**2+a*(zb+C*m-r)**2
U=L(r0,m0)
# r1 solves L(r1,m1)=U: (1+a) r^2 -2[Bm1+a(zb+Cm1)] r + (Bm1)^2+a(zb+Cm1)^2-U=0
A2=1+a; A1=-2*(B*m1+a*(zb+C*m1)); A0=(B*m1)**2+a*(zb+C*m1)**2-U; disc=A1*A1-4*A2*A0
ok&=disc>0
res={'a':[0,0],'b':[0,0]}
for sgn in (-1,1):
    r1=(-A1+sgn*np.sqrt(np.where(disc>0,disc,0)))/(2*A2)
    P0=B*m0-r0; e0=zb+C*m0-r0; P1=B*m1-r1; e1=zb+C*m1-r1
    dP=P1-P0
    ca=ok&(e1>=0)&(P1+a*e1>0); cb=ok&(e0<=0)&(P0+a*e0<0)
    res['a'][0]+=ca.sum(); res['a'][1]+=(ca&(dP<=0)).sum()
    res['b'][0]+=cb.sum(); res['b'][1]+=(cb&(dP<=0)).sum()
print('case (a): draws %d, dP<=0: %d'%tuple(res['a']))
print('case (b): draws %d, dP<=0: %d'%tuple(res['b']))
