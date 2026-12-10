# Conventional branch: q as a function of D. The fixed point is a quadratic in q once multiplied by (1-q rho).
import numpy as np
def G(qv,D,s,b,k,sg,rho,a):
    disc=a*(a+4*D*(1-D)); u=((2*D+a)+np.sqrt(disc))/(2*(1+a)); psi=k*(D/s-1)/(b*rho)
    if abs(D-1)<1e-12: R,X=1.0,0.0
    else: R=(D-u)/(D-1); X=(1-u)*b*rho*psi/(k*(D-1))
    return psi*(1-qv*rho)-((1-qv*rho)*(qv*k*(1+sg*rho*psi)+qv*b*rho*psi+(1-qv)*b*rho*psi*R)+qv*k*rho*(qv*(1+sg*rho*psi)+(1-qv)*X))
def q_of_D(D,*p):
    y=[G(x,D,*p) for x in (0.,0.5,1.)]; c2=2*(y[0]-2*y[1]+y[2]); c1=y[2]-y[0]-c2; c0=y[0]
    rs=np.roots([c2,c1,c0]) if abs(c2)>1e-15 else np.array([-c0/c1])
    rs=[r.real for r in rs if abs(r.imag)<1e-12 and -1e-10<=r.real<1]
    return min(rs) if rs else np.nan
def qstar(s,b,k,sg,rho): return (1-s)*(1-b*rho)/(rho*(s*b+(1-s)*(1-b*rho+sg*k)))
if __name__=='__main__':
    rng=np.random.default_rng(1); bad=0; N=3000
    for t in range(N):
        s=rng.uniform(0.05,0.99); rho=rng.uniform(0.05,0.99); b=rng.uniform(0.9,0.999); k=10**rng.uniform(-2.5,0); sg=10**rng.uniform(-1,1); a=10**rng.uniform(-2,3)
        p=(s,b,k,sg,rho,a)
        Ds=np.linspace(s,1,201); qq=np.array([q_of_D(D,*p) for D in Ds])
        mono=np.all(np.diff(qq)>0); ok0=abs(qq[0])<1e-9; ok1=abs(qq[-1]-qstar(s,b,k,sg,rho))<1e-7*max(1,qstar(s,b,k,sg,rho))
        if not (mono and ok0 and ok1):
            bad+=1
            if bad<6: print(dict(s=s,rho=rho,k=k,sg=sg,a=a),qq[:2],qq[-2:],qstar(s,b,k,sg,rho),mono,ok0,ok1)
    print(f"{N} draws, {bad} flagged")
