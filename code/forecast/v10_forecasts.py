"""Forecast-horizon responses to a policy shock on the D1-selected conventional linear branch with floor risk.
Per unit of nu in an unconstrained period: dpi_t/kappa = B-c, dE x_t = sA-c, actual dx_t = C-c, dE pi_{t+h} = psi rho^h s,
dE x_{t+h} = chi rho^h s (chi = psi(1-beta rho)/kappa, Lemma C). D(q) solves G(q,D)=(1-q)G0+qG1=0 on (s,D_M)."""
import sys, os; sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from closed_forms import u_conv,G0,G1,qM,qstar,beta,kappa,sigma
from mpmath import mpf, findroot, mp
def branch(s,rho,a,q):
    s,rho,a,q=map(mpf,(s,rho,a,q))
    if q==0: D=s
    else:
        DM,_=qM(s,rho,a); f=lambda D:(1-q)*G0(D,s,rho,a)+q*G1(D,s,rho)
        import numpy as np
        xs=[s+(DM-s)*k/400 for k in range(1,401)]; v=[f(x) for x in xs]
        D=None
        for k in range(399):
            if v[k]*v[k+1]<=0: D=findroot(f,(xs[k],xs[k+1]),solver='bisect'); break
        if D is None: return None
    psi=kappa*(D/s-1)/(beta*rho); chi=psi*(1-beta*rho)/kappa; A=1+rho*chi+sigma*rho*psi
    B=s*(A+beta*rho*psi/kappa); C=s*(A-1); u=u_conv(D,a); c=u+C
    return dict(D=D,psi=psi,chi=chi,B=B,C=C,c=c,dpi=kappa*(B-c),dEx0=s*A-c,dx=C-c,dEpi1=psi*rho*s,dEx1=chi*rho*s)
print('s rho a q | D | dpi_t | dE x_t | dx_t | dE pi_t+1 | dE x_t+1 | q_M')
for s,rho,a in [(0.5,0.5,1),(0.8,0.5,1),(0.5,0.8,1),(0.5,0.5,4),(0.5,0.9,0.5)]:
    DM,qm=qM(mpf(s),mpf(rho),mpf(a))
    for q in (0,0.01,0.05,0.09):
        if q>=min(qm,1): continue
        r=branch(s,rho,a,q)
        if r is None: print(s,rho,a,q,'no root'); continue
        print('%.1f %.1f %.1f %.2f | %.4f | %+.4f | %+.4f | %+.4f | %+.5f | %+.5f | %s'%(s,rho,a,q,r['D'],r['dpi'],r['dEx0'],r['dx'],r['dEpi1'],r['dEx1'],mp.nstr(qm,4)))
