# Round 4: stage game G(B,C,a) on [lo,hi] with lo>0 (0 excluded). Riley branch anchored at lo's full-information rate.
# k = m/r, t = log r: dk/dt = Phi(k)-k, Phi = N/Dn, N=(Bk-1)+a((1+C)k-1), Dn=B(Bk-1)+aC((1+C)k-1).
import numpy as np
from scipy.integrate import solve_ivp
def branch(B,C,a,lo,hi,npts=400):
    cFI=(B+a*(1+C))/(1+a); k0=1/cFI; t0=np.log(cFI*lo)
    Phi=lambda k:((B*k-1)+a*((1+C)*k-1))/(B*(B*k-1)+a*C*((1+C)*k-1))
    # start slightly off k0 using local expansion: avoid N=0 singular derivative issues (dk/dt=-k0 finite at k0)
    f=lambda t,y:[Phi(y[0])-y[0]]
    ev=lambda t,y: y[0]*np.exp(t)-hi; ev.terminal=True
    sol=solve_ivp(f,[t0,t0+60],[k0],events=ev,dense_output=True,rtol=1e-11,atol=1e-13,max_step=0.01)
    ts=np.linspace(t0,sol.t[-1],npts); ks=sol.sol(ts)[0]; rs=np.exp(ts); zs=ks*rs
    return zs,rs,ks,Phi
def L(r,m,z,B,C,a): return (B*m-r)**2+a*(z+C*m-r)**2
def check(B,C,a,lo,hi):
    zs,rs,ks,Phi=branch(B,C,a,lo,hi)
    U=L(rs,zs,zs,B,C,a)
    # global IC: each type vs mimicking every other on-path point
    icgap=min(min(L(rs,zs,z,B,C,a)-U[i]) for i,z in enumerate(zs))
    # conventional everywhere? pi=kap(Bm-r): d pi/dz = B - r'(z) ; r'(z)=1/Phi
    phis=np.array([Phi(k) for k in ks[1:]]); backfire=np.any(B*phis>1)
    # off-path: rates below r(lo) and above r(hi). belief-free deterrence?  minimal gain over m in [lo,hi]
    ms=np.linspace(lo,hi,301); worst_bf=np.inf; d1fail=False
    for r in list(rs[0]*np.array([0.999,0.99,0.9,0.5,0.1,-0.5]))+list(rs[-1]*np.array([1.001,1.01,1.1,1.5,3])):
        G=np.array([[U[i]-L(r,m,z,B,C,a) for m in ms] for i,z in enumerate(zs[::4])])  # gain>0 means deviation profitable
        worst_bf=min(worst_bf,-G.max())
        if G.max()>1e-12:
            # D1 with mean beliefs: weak sets W_z, strict sets S_z on grid; survivors; can some belief in hull deter?
            W=G>=-1e-12; S=G>1e-12; zz=zs[::4]; surv=[]
            for j in range(len(zz)):
                if not W[j].any(): continue
                if not any(k!=j and np.all(S[k][W[j]]) for k in range(len(zz))): surv.append(j)
            if surv:
                lo_s,hi_s=zz[min(surv)],zz[max(surv)]
                ok=[not G[:,i].max()>1e-12 for i,m in enumerate(ms) if lo_s-1e-12<=m<=hi_s+1e-12]
                if not any(ok): d1fail=True
            else:
                if all(G[:,i].max()>1e-12 for i in range(len(ms))): d1fail=True
    return icgap,backfire,worst_bf,d1fail,zs[-1]
if __name__=="__main__":
    rng=np.random.default_rng(11); res=dict(n=0,ic_bad=0,backfire=0,bf_viol=0,d1fail=0)
    for t in range(150):
        C=rng.uniform(0,1.5); D=rng.uniform(0.05,1.0); B=C+D; a=10**rng.uniform(-1,1.5)
        lo=rng.uniform(0.05,1); hi=lo+rng.uniform(0.1,3)
        ic,bfr,wbf,d1,zend=check(B,C,a,lo,hi); res['n']+=1
        res['ic_bad']+=ic<-1e-9; res['backfire']+=bfr; res['bf_viol']+=wbf<-1e-9; res['d1fail']+=d1
    print(res)
