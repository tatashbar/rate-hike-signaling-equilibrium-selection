# Proper D1 containment with the truncation at |m|<=1: z' removed if weak set of z' is inside strict set of some z.
import numpy as np
from r2_d1_C import L, roots
def sets(r,z,B,C,a,U):
    al=B*B+a*C*C; be=-2*B*r+2*a*C*(z-r); ga=r*r+a*(z-r)**2-U
    disc=be*be-4*al*ga
    if disc<=0: return None
    lo=(-be-np.sqrt(disc))/(2*al); hi=(-be+np.sqrt(disc))/(2*al)
    return lo,hi   # open strict-gain interval (lo,hi); weak set [lo,hi]
def surv(r,B,C,a,c,zs,M=1.0):
    U=[L(c*z,z,z,B,C,a) for z in zs]; S=[sets(r,z,B,C,a,U[j]) for j,z in enumerate(zs)]
    eff=[]
    for Sj in S:
        if Sj is None or Sj[1]<=-M or Sj[0]>=M: eff.append(None); continue
        eff.append((max(Sj[0],-M),min(Sj[1],M),Sj[0]<-M,Sj[1]>M))  # flags: strict at endpoint -M / M
    out=[]
    for j,E in enumerate(eff):
        if E is None: continue
        dom=False
        for k,F in enumerate(eff):
            if F is None or k==j: continue
            left_ok = (F[0]<E[0]-1e-12) or (F[2] and E[0]<=-M+1e-15)
            right_ok= (F[1]>E[1]+1e-12) or (F[3] and E[1]>=M-1e-15)
            if left_ok and right_ok: dom=True; break
        if not dom: out.append(zs[j])
    return out
if __name__=="__main__":
    zs=np.linspace(-1,1,2001); rng=np.random.default_rng(3); pm=0; tot=0
    for t in range(200):
        C=rng.uniform(0,1.5); D=rng.uniform(0.05,1.2); B=C+D; a=rng.choice([0.3,1,4,20])
        for c in roots(B,C,a):
            if c>=B: continue
            for r in [c+1e-3,c+0.02,c+0.3]:
                sv=surv(r,B,C,a,c,zs); tot+=1
                if len(sv)==1 and sv[0]==1.0: pm+=1
                elif t<5: print(B,C,a,c,r,sv[:3],sv[-3:],len(sv))
    print(f"point mass at top: {pm}/{tot}")
