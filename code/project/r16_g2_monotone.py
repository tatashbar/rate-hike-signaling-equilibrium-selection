"""G2: (a) when K1=(1-rho)(1-beta rho)-sigma kappa rho >= 0, q(D) is strictly increasing on (s,D_M]
(proved in NOTES); (b) in general, q(D) increasing on (s,D_M) iff dG/dD(q_M,D_M) >= 0.
Float checks on random draws.  Run: python3 -I r16_g2_monotone.py"""
import numpy as np
rng=np.random.default_rng(7)
def parts(D,s,rho,a,b,gk):
    x=b*rho; y=1-D; S=np.sqrt(a*a+4*a*y*(1-y)); E=2*y+a+S
    W=1-x+x*2*y/E; K1=(1-rho)*(1-x)-gk*rho
    return W,K1,x,2*a/(S*E)
cA=cAbad=0; cB=cBbad=0
for t in range(40000):
    s=rng.uniform(0.01,0.99); rho=rng.uniform(0.01,0.99); b=rng.uniform(0.5,0.999); gk=10**rng.uniform(-3,1.5); a=10**rng.uniform(-3,3)
    DM=1-rho*(1-s); D=np.unique(np.concatenate([s+(DM-s)*np.geomspace(1e-7,1,3000),DM-(DM-s)*np.geomspace(1e-9,0.5,1500)]))
    W,K1,x,dphi=parts(D,s,rho,a,b,gk); N=x*s/(D-s)-K1; q=W/(W+N)
    mono=np.all(np.diff(q)>0)
    if K1>=0:
        cA+=1; cAbad+= (not mono)
    # (b): only meaningful when q_M<1 i.e. N(D_M)>0
    if N[-1]>0:
        cB+=1
        WM,_,_,dpM=parts(DM,s,rho,a,b,gk); t_=DM-s; kap=1.0  # kappa scales out of the sign
        psi=t_/(s*x); dpsi=1/(s*x); G0=psi*WM; G1=psi*K1-1; qM=G0/(G0-G1)
        d=(1-qM)*(dpsi*WM-psi*x*dpM)+qM*dpsi*K1
        if (d>=0)!=mono: cBbad+=1
print('(a) draws with K1>=0:',cA,' q(D) not strictly increasing:',cAbad)
print('(b) draws with q_M<1:',cB,' mismatch between monotonicity and sign of dG/dD(q_M,D_M):',cBbad)
