# Belief-free deterrence: conventional linear eq of G(B,C,a), D in (0,1], interval [lo,hi] with lo<0<hi.
# Check min over m in [lo,hi], r outside [c lo, c hi], z in [lo,hi] of L(r,m,z)-U*(z) >= 0 (exact minimization in m and r on boxes).
import numpy as np
def roots(B,C,a):
    D=B-C; disc=a*(a+4*D*(1-D)); return [((2*D+a)+np.sqrt(disc))/(2*(1+a))+C]
def minL_side(z,B,C,a,c,lo,hi,side):
    # minimize convex quadratic L over m in [lo,hi], r in R_side (r>=c*hi or r<=c*lo): check KKT candidates
    al=np.array([[B*B+a*C*C, -(B+a*C)],[-(B+a*C),1+a]]); lin=np.array([2*a*C*z, -2*a*z])
    def Lf(r,m): return (B*m-r)**2+a*(z+C*m-r)**2
    cands=[]
    rb=c*hi if side>0 else c*lo
    # interior unconstrained
    sol=np.linalg.solve(2*al,-lin); m0,r0=sol
    if lo<=m0<=hi and ((r0>=rb) if side>0 else (r0<=rb)): cands.append(Lf(r0,m0))
    # r on boundary rb, m free in box
    mh=(B*rb+a*C*(rb-z))/(B*B+a*C*C); mh=min(max(mh,lo),hi); cands.append(Lf(rb,mh))
    for mb in (lo,hi):
        rh=(B*mb+a*(z+C*mb))/(1+a)
        rh=max(rh,rb) if side>0 else min(rh,rb); cands.append(Lf(rh,mb))
    return min(cands)
rng=np.random.default_rng(7); worst=1e9; n=0
for t in range(4000):
    C=rng.uniform(0,3); D=rng.uniform(0.01,1.0); B=C+D; a=10**rng.uniform(-1.5,2)
    lo=-rng.uniform(0.05,1); hi=rng.uniform(0.05,1)
    c=roots(B,C,a)[0]
    for z in np.linspace(lo,hi,201):
        U=(B-c)**2*z*z+a*(1+C-c)**2*z*z
        for side in (1,-1):
            g=minL_side(z,B,C,a,c,lo,hi,side)-U; n+=1
            worst=min(worst,g/(1e-12+max(hi,-lo)**2))
print("checks",n,"worst scaled gap",worst)
