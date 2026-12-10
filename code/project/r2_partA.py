# Round 2, Part A with floor risk q>0, Gaussian/linear stationary MPBE, including the unconstrained continuation.
import numpy as np
from scipy.optimize import fsolve
def roots_u(D,a):
    disc=a*(a+4*D*(1-D))
    if disc<0: return []
    return sorted([((2*D+a)-np.sqrt(disc))/(2*(1+a)),((2*D+a)+np.sqrt(disc))/(2*(1+a))])
def system(v,q,beta,kap,sig,rho,s,a,pick):
    chi,psi=v
    A=1+rho*chi+sig*rho*psi
    Bh=A+beta*rho*psi/kap
    B=s*Bh; C=s*(A-1); D=B-C
    us=roots_u(D,a)
    if not us: return [1e3,1e3]
    u=us[1] if pick=='large' else us[0]
    if abs(D-1)<1e-9: return [1e3,1e3]
    chi_c=A; psi_c=kap*A+beta*rho*psi
    chi_u=(1-u)*(beta*rho*psi/kap)/(D-1)
    psi_u=beta*rho*psi*(D-u)/(D-1)
    return [chi-(q*chi_c+(1-q)*chi_u), psi-(q*psi_c+(1-q)*psi_u)]
def solve(q,beta=0.99,kap=0.1,sig=1.0,rho=0.8,s=0.5,a=1.0,pick='large',guess=(0.,0.)):
    sol,info,ier,msg=fsolve(system,guess,args=(q,beta,kap,sig,rho,s,a,pick),full_output=True)
    if ier!=1 or max(abs(np.array(system(sol,q,beta,kap,sig,rho,s,a,pick))))>1e-9: return None
    chi,psi=sol; A=1+rho*chi+sig*rho*psi; Bh=A+beta*rho*psi/kap; B=s*Bh; C=s*(A-1); D=B-C
    u=roots_u(D,a)[1 if pick=='large' else 0]; c=u+C
    return dict(chi=chi,psi=psi,A=A,B=B,C=C,D=D,u=u,c=c,conv=c>B)
if __name__=="__main__":
    for s in [0.5,0.8,0.95]:
        for rho in [0.5,0.8,0.95]:
            row=[]; g=(0.,0.)
            for q in np.linspace(0,0.6,13):
                r=solve(q,s=s,rho=rho,guess=g)
                if r is None: row.append(f"q={q:.2f}:none"); continue
                g=(r['chi'],r['psi']); row.append(f"q={q:.2f}:D={r['D']:.3f}")
            print(f"s={s} rho={rho}: "+"  ".join(row))
