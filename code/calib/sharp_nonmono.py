import sys; sys.dont_write_bytecode=True
import numpy as np
b=0.99
import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'coverage.py')).read().split('def qstar')[0].split('b = 0.99')[1])
rng=np.random.default_rng(7)
for _ in range(20000):   # same draws as the lemma loop consumed: replicate by re-drawing that loop's numbers
    rng.uniform(-2,3); rng.uniform(0.01,0.999); rng.uniform(0,0.5); rng.uniform(0.01,1); rng.uniform(0.01,3); rng.uniform(0,1)
cnt=0
for _ in range(20000):
    s=rng.uniform(0.02,0.95); rho=rng.uniform(0.05,0.99); k=10**rng.uniform(-3,0); sg=10**rng.uniform(-1.3,0.7); a=10**rng.uniform(-2,4)
    DM=1-rho*(1-s); Ds=np.linspace(s+1e-7,DM,400)
    g0=np.array([G(0.,D,s,k,sg,rho,a) for D in Ds]); g1=np.array([G(1.,D,s,k,sg,rho,a) for D in Ds])
    if g1[-1]>=0: continue
    q=g0/(g0-g1); ok=np.isfinite(q)&(q>0); d=np.diff(q[ok])
    if (d<=0).any():
        qq=q[ok]; i=np.where(d<=0)[0]
        print('s=%.3f rho=%.3f k=%.4f sg=%.3f a=%.3g | qM=%.4g max q=%.4g at D=%.4f (DM %.4f) | first decrease at D=%.4f q=%.3g, min d=%.2e, g1 sign change %s'%(
            s,rho,k,sg,a,q[-1],np.nanmax(qq),Ds[ok][np.argmax(qq)],DM,Ds[ok][i[0]],qq[i[0]],d.min(),bool((np.sign(g1[:-1])!=np.sign(g1[1:])).any())))
        cnt+=1
print(cnt)
