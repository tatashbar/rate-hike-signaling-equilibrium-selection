# q_M: smallest positive root of G(q, D_M), D_M = 1 - rho(1-s): largest q for which the bounded-shock
# shifted interval provably keeps 0 inside on a conventional fixed point found by the IVT in D.
import numpy as np
from r2_qcurve import G, qstar
def u_conv(D,a): return ((2*D+a)+np.sqrt(a*(a+4*D*(1-D))))/(2*(1+a))
def qM(s,b,k,sg,rho,a):
    DM=1-rho*(1-s); y=[G(x,DM,s,b,k,sg,rho,a) for x in (0.,0.5,1.)]
    c2=2*(y[0]-2*y[1]+y[2]); c1=y[2]-y[0]-c2; c0=y[0]
    rs=np.roots([c2,c1,c0]); rs=sorted(r.real for r in rs if abs(r.imag)<1e-12 and r.real>0)
    return (rs[0] if rs else np.inf), DM
if __name__=="__main__":
    b,k,sg=0.99,0.1,1.0
    print("s rho a | q* | D_M q_M | response at q_M / response at q=0")
    for s,rho in [(0.5,0.5),(0.8,0.5),(0.5,0.8),(0.8,0.8),(0.95,0.5)]:
        for a in [1.0,10.0]:
            qs=qstar(s,b,k,sg,rho); qm,DM=qM(s,b,k,sg,rho,a)
            resp=lambda D:(u_conv(D,a)-D)
            print(f"{s} {rho} {a} | {qs:.4f} | {DM:.3f} {qm:.4f} | {resp(DM)/resp(s):.3f}")
    # sanity: G(0,D_M)>0 and G(q,s)=-q*kappa
    rng=np.random.default_rng(9); bad=0
    for t in range(3000):
        s=rng.uniform(0.05,0.99); rho=rng.uniform(0.05,0.99); bb=rng.uniform(0.9,0.999); kk=10**rng.uniform(-2.5,0); ss=10**rng.uniform(-1,1); a=10**rng.uniform(-2,3)
        DM=1-rho*(1-s); qv=rng.uniform(0,1)
        if not (G(0.,DM,s,bb,kk,ss,rho,a)>0 and abs(G(qv,s,s,bb,kk,ss,rho,a)+qv*kk)<1e-12): bad+=1
        qm,_=qM(s,bb,kk,ss,rho,a)
        if qm<1:
            # verify a fixed point D in (s,DM) exists for q=0.99*qm by sign change
            qq=0.99*qm; Ds=np.linspace(s,DM,400); v=[G(qq,D,s,bb,kk,ss,rho,a) for D in Ds]
            if not (v[0]<0 and v[-1]>0): bad+=1
    print("sanity failures:",bad)
