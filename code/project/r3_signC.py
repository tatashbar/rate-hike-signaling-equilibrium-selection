# Sign of C=s(A-1) at conventional fixed points with s<D<1, and at all fixed points found; plus q_M at D_M=1-rho(1-s).
import numpy as np
from r2_qcurve import G as Gq, qstar
def fp_quantities(D,qv,s,b,k,sg,rho,a):
    disc=a*(a+4*D*(1-D)); u=((2*D+a)+np.sqrt(disc))/(2*(1+a)); psi=k*(D/s-1)/(b*rho)
    X=(1-u)*b*rho*psi/(k*(D-1)); chi=(qv*(1+sg*rho*psi)+(1-qv)*X)/(1-qv*rho)
    A=1+rho*chi+sg*rho*psi; return s*(A-1),u,psi,chi
def roots_q(D,*p):
    y=[Gq(x,D,*p) for x in (0.,0.5,1.)]; c2=2*(y[0]-2*y[1]+y[2]); c1=y[2]-y[0]-c2; c0=y[0]
    rs=np.roots([c2,c1,c0]) if abs(c2)>1e-15 else np.array([-c0/c1])
    return sorted(r.real for r in rs if abs(r.imag)<1e-12 and r.real>1e-12)
rng=np.random.default_rng(5); minC=1e9; worst=None; N=4000
for t in range(N):
    s=rng.uniform(0.05,0.99); rho=rng.uniform(0.05,0.99); b=rng.uniform(0.9,0.999); k=10**rng.uniform(-2.5,0); sg=10**rng.uniform(-1,1); a=10**rng.uniform(-2,3)
    p=(s,b,k,sg,rho,a)
    for D in np.linspace(s+1e-6,1-1e-6,60):
        for qv in roots_q(D,*p):
            if qv>=1: continue
            Cv,u,psi,chi=fp_quantities(D,qv,*p)
            if Cv<minC: minC=Cv; worst=dict(s=s,rho=rho,k=k,sg=sg,a=a,D=D,q=qv,C=Cv,chi=chi,psi=psi)
print("min C over conventional fixed points with s<D<1:",minC); print(worst)
