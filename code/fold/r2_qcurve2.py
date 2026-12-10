# Shape of the Gaussian linear branch q(D) on [s,1] over random parameter draws (Section 5.2).
# Draws: s, rho ~ U[0.05,0.99]; beta ~ U[0.9,0.999]; log10 kappa ~ U[-2.5,0]; log10 sigma ~ U[-1,1]; log10 a ~ U[-2,3]; independent.
import numpy as np
from r2_qcurve import q_of_D, qstar
rng=np.random.default_rng(2); N=3000; stats=dict(qs_ge1=0,mono=0,fold=0,fold_max_above_qs=0,below_s=0); worst=1.0; wp=None
for t in range(N):
    s=rng.uniform(0.05,0.99); rho=rng.uniform(0.05,0.99); b=rng.uniform(0.9,0.999); k=10**rng.uniform(-2.5,0); sg=10**rng.uniform(-1,1); a=10**rng.uniform(-2,3)
    p=(s,b,k,sg,rho,a); qs=qstar(s,b,k,sg,rho)
    lowq=[q_of_D(D,*p) for D in np.linspace(max(0.01,s-0.5),s-1e-6,60)]
    if any(np.isfinite(x) and x>1e-9 for x in lowq): stats['below_s']+=1
    if qs>=1: stats['qs_ge1']+=1; continue
    Ds=np.linspace(s,1,801); qq=np.array([q_of_D(D,*p) for D in Ds])
    if np.all(np.diff(qq)>0): stats['mono']+=1
    else:
        stats['fold']+=1; r=np.nanmax(qq)/qs
        if np.nanmax(qq)>qs*(1+1e-9) and np.nanargmax(qq)<len(Ds)-1: stats['fold_max_above_qs']+=1
        if r>worst: worst=r; wp=dict(s=s,rho=rho,k=k,sg=sg,a=a,qs=qs,qbar=np.nanmax(qq),Dfold=Ds[np.nanargmax(qq)])
print(stats); print("max qbar/q*:",worst,wp)
