# Shape-II (two-jump, backfiring-core) D1 PBE need C/D >= T(a,D). Compute T and compare with known cases.
import numpy as np, json, sys
def k_(D,a): return (D+a)/(1+a)
def ystar(D,a):
    k=k_(D,a); A=a/(1+a); Bq=2*(k-D); Cq=-(1+a)*k*k
    return (-Bq+np.sqrt(Bq*Bq-4*A*Cq))/(2*A)
def T(D,a):
    k=k_(D,a); y=ystar(D,a)
    return np.inf if y<=2*D else (2*k-D)/(y-2*D)
def Lam(D,C,a):
    k=k_(D,a); y=ystar(D,a)
    return max(1.0,y/D-1)/(1+(2*k-D)/C)
if __name__=='__main__':
    print('Prop 13: D=0.04 C=0.76 a=0.25 -> C/D=%.2f, T=%.4f, Lambda=%.3f'%(0.76/0.04,T(0.04,0.25),Lam(0.04,0.76,0.25)))
    print('core_verify pt: D=0.18 C=0.72 a=2 -> C/D=%.2f, T=%.4f'%(4,T(0.18,2.0)))
    # minimal T over a grid
    Ds=np.linspace(0.01,0.99,99); As=np.logspace(-2,2,81)
    TT=np.array([[T(D,a) for a in As] for D in Ds])
    i,j=np.unravel_index(TT.argmin(),TT.shape)
    print('min T on D in [.01,.99], a in [.01,100]: %.4f at D=%.2f a=%.3g'%(TT.min(),Ds[i],As[j]))
    for a in (0.1,0.5,1,2,4,10,100):
        print(' a=%g: min_D T=%.3f'%(a,min(T(D,a) for D in Ds)))
    # paper's computed model: s=1/2, beta=.99, kappa=.1, sigma=1, linear-branch C/D over D in (s,D_M)
    s,b,ka,sg=0.5,0.99,0.1,1.0
    worst=[]
    for rho in (0.5,0.7,0.9):
        DM=1-rho*(1-s)
        for a in (0.5,1,4):
            for D in np.linspace(s+1e-6,DM,200):
                psi=ka*(D/s-1)/(b*rho); chi=psi*(1-b*rho)/ka; C=s*rho*(chi+sg*psi)
                worst.append((C/D/T(D,a),rho,a,D,C/D,T(D,a)))
    w=max(worst); print('paper computed model, linear branch: max (C/D)/T = %.4f at rho=%g a=%g D=%.3f (C/D=%.4f, T=%.3f)'%w)
