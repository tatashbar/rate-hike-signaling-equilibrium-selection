# D1 at off-path rates for linear equilibria of G(B,C,a) with C>0, support [-1,1].
# S_z(r) = {m in [-1,1]: L(r,m,z) <= U*(z)} is an interval (L convex in m). Survivors = types whose set is not inside another's.
import numpy as np
def L(r,m,z,B,C,a): return (B*m-r)**2+a*(z+C*m-r)**2
def interval(r,z,B,C,a,Ustar):
    # solve quadratic in m: alpha m^2 + beta m + gamma <= 0
    al=B*B+a*C*C; be=-2*B*r+2*a*C*(z-r); ga=r*r+a*(z-r)**2-Ustar
    disc=be*be-4*al*ga
    if disc<0: return None
    lo=(-be-np.sqrt(disc))/(2*al); hi=(-be+np.sqrt(disc))/(2*al)
    lo,hi=max(lo,-1),min(hi,1)
    return (lo,hi) if lo<=hi else None
def survivors(r,B,C,a,c,zs):
    U=[L(c*z,z,z,B,C,a) for z in zs]
    I=[interval(r,z,B,C,a,U[j]) for j,z in enumerate(zs)]
    surv=[]
    for j,Ij in enumerate(I):
        if Ij is None: continue
        dom=any((Ik is not None and k!=j and Ik[0]<Ij[0]-1e-12 and Ik[1]>Ij[1]+1e-12) for k,Ik in enumerate(I))
        if not dom: surv.append(zs[j])
    return surv,I
def roots(B,C,a):
    D=B-C; disc=a*(a+4*D*(1-D))
    if disc<0: return []
    return [((2*D+a)-s*np.sqrt(disc))/(2*(1+a))+C for s in (1,-1)]
if __name__=="__main__":
    rng=np.random.default_rng(0); zs=np.linspace(-1,1,801)
    stats={'conv_deterred':0,'conv_broken':0,'back_broken':0,'back_ok':0}
    for t in range(300):
        C=rng.uniform(0,1.5); D=rng.uniform(0.05,0.98); B=C+D; a=rng.choice([0.3,1,4,20])
        for c in roots(B,C,a):
            conv=c>B
            broken=False
            for r in np.concatenate([c*1+np.array([1e-3,0.01,0.05,0.2,0.5]), -c*1-np.array([1e-3,0.01,0.05,0.2,0.5])]):
                sv,I=survivors(r,B,C,a,c,zs)
                if not sv: continue
                lo,hi=min(sv),max(sv)   # beliefs in conv hull of survivors
                # does every belief in [lo,hi] give some type a strict gain? test: exists m in [lo,hi] with no type gaining
                ms=np.linspace(lo,hi,201)
                anygain=[any(L(r,mm,z,B,C,a)<L(c*z,z,z,B,C,a)-1e-12 for z in zs[::8]) for mm in ms]
                if all(anygain): broken=True; break
            key=('conv_' if conv else 'back_')+('broken' if broken else ('deterred' if conv else 'ok'))
            stats[key]=stats.get(key,0)+1
    print(stats)
