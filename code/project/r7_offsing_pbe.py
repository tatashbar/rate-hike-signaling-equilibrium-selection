# Do off-path beliefs exist that support the off-singular backfiring branches as PBE? Linear stage game H=Bm, G=Cm, I=[-1,1], m0=0.
import numpy as np
from scipy.integrate import solve_ivp
rng=np.random.default_rng(11); res=dict(n=0,supported=0)
for t in range(200):
    B=rng.uniform(0.3,0.95); C=rng.uniform(0,0.9)*B; a=10**rng.uniform(-1,1); lo,hi=-1.0,1.0
    H=lambda m:B*m; G=lambda m:C*m
    for eps in (0.02,-0.02,0.1,-0.1):
        f=lambda m,r:[(B*(B*m-r[0])+a*C*(m+C*m-r[0]))/((B*m-r[0])+a*(m+C*m-r[0]))]
        R=solve_ivp(f,[0,hi],[eps],rtol=1e-10,atol=1e-12,dense_output=True); L=solve_ivp(f,[0,lo],[eps],rtol=1e-10,atol=1e-12,dense_output=True)
        zs=np.linspace(lo,hi,401); r=np.where(zs>=0,R.sol(np.maximum(zs,0))[0],L.sol(np.minimum(zs,0))[0])
        U=(H(zs)-r)**2+a*(zs+G(zs)-r)**2; res['n']+=1
        ok=True
        for rr in np.concatenate([np.linspace(r[0]-3,r[0]-1e-4,300),np.linspace(r[-1]+1e-4,r[-1]+3,300)]):
            mp=np.linspace(lo,hi,401)  # candidate point beliefs
            gains=((H(mp)[:,None]-rr)**2+a*(zs[None,:]+G(mp)[:,None]-rr)**2)-U[None,:]
            if not (gains.min(axis=1)>=-1e-12).any(): ok=False; break
        res['supported']+=ok
print(res)
