# Round 2 Part A: reduce the q>0 stationary fixed point to one equation in D.
# Derivation (see round2.md 2.1): D = s(1+beta*rho*psi/kap), psi=kap(D/s-1)/(beta rho).
import numpy as np, sympy as sp
def roots_u(D,a):
    disc=a*(a+4*D*(1-D))
    if disc<0: return []
    sq=np.sqrt(disc); return [((2*D+a)-sq)/(2*(1+a)),((2*D+a)+sq)/(2*(1+a))]
def F(D,u,q,beta,kap,sig,rho,s):
    psi=kap*(D/s-1)/(beta*rho)
    chi=(q*(1+sig*rho*psi)+(1-q)*(1-u)*beta*rho*psi/(kap*(D-1)))/(1-q*rho)
    A=1+rho*chi+sig*rho*psi
    return psi-(q*kap*A+q*beta*rho*psi+(1-q)*beta*rho*psi*(D-u)/(D-1)), chi, psi, A
def all_fp(q,beta,kap,sig,rho,s,a,Dmax=None,n=200001):
    if Dmax is None: Dmax=0.5+0.5*np.sqrt(1+a)  # real roots need D<=Dmax
    Ds=np.linspace(1e-6,Dmax-1e-9,n); out=[]
    for br in (0,1):
        vals=[]
        for D in Ds:
            us=roots_u(D,a)
            vals.append(F(D,us[br],q,beta,kap,sig,rho,s)[0] if us and abs(D-1)>1e-7 else np.nan)
        vals=np.array(vals)
        for i in range(len(Ds)-1):
            if np.isfinite(vals[i]) and np.isfinite(vals[i+1]) and vals[i]*vals[i+1]<0 and abs(Ds[i]-1)>1e-3:
                lo,hi=Ds[i],Ds[i+1]
                for _ in range(80):
                    mid=(lo+hi)/2; fm=F(mid,roots_u(mid,a)[br],q,beta,kap,sig,rho,s)[0]
                    if fm*F(lo,roots_u(lo,a)[br],q,beta,kap,sig,rho,s)[0]<=0: hi=mid
                    else: lo=mid
                D=(lo+hi)/2; u=roots_u(D,a)[br]; _,chi,psi,A=F(D,u,q,beta,kap,sig,rho,s)
                C=s*(A-1); c=u+C; B=D+C
                if abs(_)<1e-8: out.append(dict(br='+' if br else '-',D=D,u=u,c=c,B=B,C=C,psi=psi,chi=chi,conv=u>D))
    return out
if __name__=="__main__":
    base=dict(beta=0.99,kap=0.1,sig=1.0)
    for a in [1.0,10.0,50.0]:
      for s in [0.5,0.8,0.95]:
        for rho in [0.5,0.8,0.95]:
            line=[]
            for q in [0.0,0.02,0.05,0.1,0.2,0.3]:
                fps=all_fp(q,rho=rho,s=s,a=a,n=20001,**base)
                line.append(f"q={q}:"+",".join(f"{f['br']}{f['D']:.3f}{'C' if f['conv'] else 'X'}" for f in fps) if fps else f"q={q}:none")
            print(f"a={a} s={s} rho={rho}: "+" | ".join(line))
