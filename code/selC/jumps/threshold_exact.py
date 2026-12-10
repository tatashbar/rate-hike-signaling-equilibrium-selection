# Sharper necessary condition using that the shape-II core is exactly w=u_- z (phase portrait: the only
# orbits through the origin are the rays). |z1|=1, zeta=z2. Upper gap, r -> r_b2, needs a survivor in [z1,0]:
#  separated core z: |z|[C(D-2u)-D u] >= D(2k-u+C) zeta, |z|<=1
#  jump type z1: exists t in [-d1,d1] with y^2+2y((k-D)-t)+(1+a)t^2 <= (1+a)d1^2, y >= D((2k-u+C)zeta+(u+C))/C, d1=k-u
# Lower gap: same with zeta -> 1/zeta (symmetry L(-r,-m,-z)=L(r,m,z)).
import numpy as np
from threshold import k_, T
def um(D,a): return ((2*D+a)-np.sqrt(a*(a+4*D*(1-D))))/(2*(1+a))
def upper_ok(zeta,D,C,a):
    u=um(D,a); k=k_(D,a)
    co=C*(D-2*u)-D*u
    if co>0 and D*(2*k-u+C)*zeta<=co: return True
    d1=k-u; y=D*((2*k-u+C)*zeta+(u+C))/C
    t=min(max(y/(1+a),-d1),d1)
    return y*y+2*y*((k-D)-t)+(1+a)*t*t<=(1+a)*d1*d1
def feasible(D,C,a):
    zs=np.logspace(-3,3,601)
    return any(upper_ok(z,D,C,a) and upper_ok(1/z,D,C,a) for z in zs)
def Te(D,a):
    lo,hi=1e-3,1e4
    if not feasible(D,hi*D,a): return np.inf
    for _ in range(60):
        mid=np.sqrt(lo*hi)
        if feasible(D,mid*D,a): hi=mid
        else: lo=mid
    return hi
if __name__=='__main__':
    for D,a in [(0.04,0.25),(0.18,2.0),(0.5,1),(0.75,4),(0.3,0.5),(0.9,10)]:
        print('D=%.2f a=%g: T(closed form)=%.3f  T_exact-core=%.3f'%(D,a,T(D,a),Te(D,a)))
