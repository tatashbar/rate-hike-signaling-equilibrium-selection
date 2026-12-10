# Round 6: stationary MPBE in function space with bounded shocks.
# e, nu ~ U[-1,1] (Assumption LR-b with n1=n2=1, s=1/2); y=e+nu, e|y ~ U[max(-1,y-1),min(1,y+1)], E[e|y]=y/2.
# Unknowns: Pi(p), X(p) = expected inflation/output in a period with prior p (before constrained status is drawn).
# Unconstrained stage: L=(H(m)-r)^2+a(y+G(m)-r)^2, H=m/2+G+(beta/kap)E[Pi'|m], G=E[X'|m]+sigma E[Pi'|m], Pi'=Pi(rho(p+e)).
# Stage play: D1 increasing-separating per Theorem N: anchor at boundary FI if zero point excluded, else conventional branch through it.
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.integrate import solve_ivp
from numpy.polynomial.legendre import leggauss
GL_x,GL_w=leggauss(24)
class Model:
    def __init__(s,rho,q,a,beta=0.99,kap=0.1,sig=1.0,Np=61,Nm=401):
        s.rho,s.q,s.a,s.beta,s.kap,s.sig=rho,q,a,beta,kap,sig
        s.Pb=rho/(1-rho); s.pg=np.linspace(-s.Pb,s.Pb,Np); s.mg=np.linspace(-2,2,Nm)
        s.ydens=(2-np.abs(s.mg))/4
    def cond_exp(s,F,p,m):
        lo=np.maximum(-1,m-1); hi=np.minimum(1,m+1); mid=(lo+hi)/2; half=(hi-lo)/2
        e=mid[:,None]+half[:,None]*GL_x[None,:]
        return (F(s.rho*(p+e))*GL_w[None,:]).sum(1)/2.0
    def uncond(s,F,p):
        e=GL_x; return (F(s.rho*(p+e))*GL_w).sum()/2.0
    def stage(s,Pi,X,p,collect=False):
        a,mg=s.a,s.mg
        EPi=s.cond_exp(Pi,p,mg); EX=s.cond_exp(X,p,mg)
        Gm=EX+s.sig*EPi; Hm=mg/2+Gm+(s.beta/s.kap)*EPi
        Hs=CubicSpline(mg,Hm); Gs=CubicSpline(mg,Gm); Hd=Hs.derivative(); Gd=Gs.derivative()
        Delta=mg+Gm-Hm
        rFI=lambda m:(Hs(m)+a*(m+Gs(m)))/(1+a)
        def rhs(r,mv):
            m=mv[0]; P=Hs(m)-r; Q=m+Gs(m)-r
            return [(P+a*Q)/(Hd(m)*P+a*Gd(m)*Q)]
        def run(m0,r0,direction,mstop):
            ev=lambda r,mv: mv[0]-mstop; ev.terminal=True
            span=[r0,r0+direction*1e3]
            sol=solve_ivp(rhs,span,[m0],events=ev,rtol=1e-9,atol=1e-11,max_step=0.02,dense_output=False)
            return sol.t,sol.y[0]
        if Delta.min()>0:   # zero point below interval: anchor at lo=-2? Delta>0 means band above r_FI; anchor at lower end
            rs,ms=run(-2+1e-9,rFI(-2+1e-9),+1,2.0); kind='anchor_lo'
        elif Delta.max()<0:
            rs,ms=run(2-1e-9,rFI(2-1e-9),-1,-2.0); rs,ms=rs[::-1],ms[::-1]; kind='anchor_hi'
        else:
            i=np.where(np.diff(np.sign(Delta))!=0)[0][0]
            # root of Delta
            from scipy.optimize import brentq
            m0=brentq(lambda m: m+Gs(m)-Hs(m),mg[i],mg[i+1])
            B=float(Hd(m0)); C=float(Gd(m0)); D=B-C
            u=((2*D+a)+np.sqrt(a*(a+4*D*(1-D))))/(2*(1+a)); c=u+C
            h=1e-4; r0=float(Hs(m0))
            ru,mu=run(m0+h,r0+c*h,+1,2.0); rd,md=run(m0-h,r0-c*h,-1,-2.0)
            rs=np.concatenate([rd[::-1],[r0],ru]); ms=np.concatenate([md[::-1],[m0],mu]); kind='through_zero'
        # r(y) on the m-grid
        order=np.argsort(ms); ry=np.interp(mg,ms[order],rs[order])
        Piu=s.kap*np.sum((Hm-ry)*s.ydens)*(mg[1]-mg[0])
        Xu=np.sum((Gm+mg/2-ry)*s.ydens)*(mg[1]-mg[0])
        if not collect: return Piu,Xu
        if collect=='arrays': return dict(m=mg,r=ry,H=Hm,G=Gm,Delta=Delta,dens=s.ydens)
        # diagnostics on the branch
        Dl=Hd(mg)-Gd(mg); Gp=Gd(mg)
        rp=np.gradient(ry,mg); inner=(np.abs(mg)<1.98)
        slack=(rp-Hd(mg))[inner]
        P=Hm-ry; Q=mg+Gm-ry; band=(Q*(P+a*Q))[inner]
        return dict(Piu=Piu,Xu=Xu,kind=kind,Dmax=Dl.max(),Dmin=Dl.min(),Gpmin=Gp.min(),slack=slack.min(),bandmax=band.max())
    def update(s,Piv,Xv):
        Pi=CubicSpline(s.pg,Piv); X=CubicSpline(s.pg,Xv)
        newP=np.zeros_like(Piv); newX=np.zeros_like(Xv)
        for j,p in enumerate(s.pg):
            Pbar=s.uncond(Pi,p); Xbar=s.uncond(X,p)
            Pic=s.beta*Pbar+s.kap*(Xbar+s.sig*Pbar+p); Xc=Xbar+s.sig*Pbar+p
            Piu,Xu=s.stage(Pi,X,p)
            newP[j]=s.q*Pic+(1-s.q)*Piu; newX[j]=s.q*Xc+(1-s.q)*Xu
        return newP,newX
    def solve(s,init=None,damp=0.5,tol=1e-9,maxit=400,verbose=False):
        Piv=np.zeros_like(s.pg) if init is None else init[0].copy(); Xv=np.zeros_like(s.pg) if init is None else init[1].copy()
        for it in range(maxit):
            nP,nX=s.update(Piv,Xv); err=max(abs(nP-Piv).max(),abs(nX-Xv).max())
            Piv=damp*nP+(1-damp)*Piv; Xv=damp*nX+(1-damp)*Xv
            if verbose and it%10==0: print(it,err,flush=True)
            if err<tol: return Piv,Xv,it,err
        return Piv,Xv,maxit,err
    def diagnose(s,Piv,Xv):
        Pi=CubicSpline(s.pg,Piv); X=CubicSpline(s.pg,Xv); out=[]
        for p in s.pg: out.append(s.stage(Pi,X,p,collect=True))
        return out
