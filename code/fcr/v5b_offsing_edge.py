"""Our own rerun of the off-singular support search (Prop O'), tabulated by output weight a.
Same method as code/r7_offsing_pbe.py (point beliefs, all types), coarser grids, new seed.
v5b: adds a geometric grid of off-path rates from 1e-7 to 0.05 beyond each end of the on-path range (edge windows)."""
import numpy as np
from scipy.integrate import solve_ivp
rng=np.random.default_rng(2026); tab={}
for t in range(150):
    B=rng.uniform(0.3,0.95); C=rng.uniform(0,0.9)*B; a=10**rng.uniform(-1,1); lo,hi=-1.0,1.0
    for eps in (0.02,-0.02,0.1,-0.1):
        f=lambda m,r:[(B*(B*m-r[0])+a*C*(m+C*m-r[0]))/((B*m-r[0])+a*(m+C*m-r[0]))]
        R=solve_ivp(f,[0,hi],[eps],rtol=1e-10,atol=1e-12,dense_output=True); L=solve_ivp(f,[0,lo],[eps],rtol=1e-10,atol=1e-12,dense_output=True)
        zs=np.linspace(lo,hi,201); r=np.where(zs>=0,R.sol(np.maximum(zs,0))[0],L.sol(np.minimum(zs,0))[0])
        U=(B*zs-r)**2+a*(zs+C*zs-r)**2
        ok=True; mp=np.linspace(lo,hi,201)
        for rr in np.concatenate([np.linspace(r[0]-3,r[0]-1e-4,200),np.linspace(r[-1]+1e-4,r[-1]+3,200),r[0]-np.geomspace(1e-7,0.05,80),r[-1]+np.geomspace(1e-7,0.05,80)]):
            gains=((B*mp[:,None]-rr)**2+a*(zs[None,:]+C*mp[:,None]-rr)**2)-U[None,:]
            if not (gains.min(axis=1)>=-1e-12).any(): ok=False; break
        k='a<1' if a<1 else ('1<=a<3' if a<3 else 'a>=3')
        n,sup=tab.get(k,(0,0)); tab[k]=(n+1,sup+ok)
for k,(n,sup) in tab.items(): print(f'{k}: {sup} of {n} supported')
print('total:',sum(v[1] for v in tab.values()),'of',sum(v[0] for v in tab.values()))
