# Check the envelope-based domination on the Riley branch: bottom deviations -> lo dominates; top -> hi dominates.
import numpy as np
from r4_riley import branch, L
rng=np.random.default_rng(12); bad=0; n=0; minslope=np.inf
for t in range(150):
    C=rng.uniform(0,1.5); D=rng.uniform(0.05,0.98); B=C+D; a=10**rng.uniform(-1,1.5)
    lo=rng.uniform(0.05,1); hi=lo+rng.uniform(0.1,3)
    zs,rs,ks,Phi=branch(B,C,a,lo,hi,npts=300); U=L(rs,zs,zs,B,C,a)
    slope=np.diff(rs)/np.diff(zs); minslope=min(minslope,(slope-B).min())
    ms=np.linspace(lo,hi,101)
    for r in [rs[0]*0.98,rs[0]*0.7,rs[0]*0.2]:
        g=np.array([[U[i]-L(r,m,z,B,C,a) for m in ms] for i,z in enumerate(zs)])
        n+=1; bad+= np.any(g[1:]>=g[0][None,:]-1e-12)
    for r in [rs[-1]*1.02,rs[-1]*1.3,rs[-1]*3]:
        g=np.array([[U[i]-L(r,m,z,B,C,a) for m in ms] for i,z in enumerate(zs)])
        n+=1; bad+= np.any(g[:-1]>=g[-1][None,:]-1e-12)
print("domination tests",n,"failures",bad,"min (r'-B) on branches",minslope)
