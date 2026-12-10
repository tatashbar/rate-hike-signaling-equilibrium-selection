"""Stationary MPBE with bounded shocks e = w*sum_{j<=n1} U_j, nu = w*sum_{j<=n1} U'_j, U~U[-1,1],
n1 = n2 (s=1/2), w = 1/sqrt(n1) so Var e = 1/3 for every n (variance normalization; n1=1 is the paper's model).
Same economics and stage play as code/project/r6_dyn.py (Theorem N: anchored Riley branch if Delta has no zero
on the type interval, else the c_+ curve through the singular point); only the shock law is general.
Conditional expectations use Gauss-Legendre on the pieces between the knots of the two Irwin-Hall densities,
so they are exact for the piecewise-polynomial densities."""
import numpy as np
from scipy.interpolate import CubicSpline, BSpline
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from numpy.polynomial.legendre import leggauss
GX,GW=leggauss(10)
def ih_density(k,w):
    """density of w*sum_{j<=k} U[-1,1]; support [-k w, k w]"""
    B=BSpline.basis_element(np.arange(k+1),extrapolate=False)
    def f(x):
        y=(np.asarray(x)/w+k)/2.0
        v=B(y); v=np.nan_to_num(v,nan=0.0); return v/(2*w)
    return f
def pieces(lo,hi,brk):
    pts=np.unique(np.concatenate([[lo,hi],brk[(brk>lo)&(brk<hi)]]))
    a,b=pts[:-1],pts[1:]; mid=(a+b)/2; half=(b-a)/2
    x=(mid[:,None]+half[:,None]*GX[None,:]).ravel(); wt=(half[:,None]*GW[None,:]).ravel(); return x,wt
class Model:
    def __init__(s,rho,q,a,n1=1,beta=0.99,kap=0.1,sig=1.0,Np=41,Nm=401):
        s.rho,s.q,s.a,s.beta,s.kap,s.sig,s.n1=rho,q,a,beta,kap,sig,n1
        w=1/np.sqrt(n1); s.S=n1*w; S=s.S; s.sh=0.5
        s.Pb=rho*S/(1-rho); s.pg=np.linspace(-s.Pb,s.Pb,Np); s.mg=np.linspace(-2*S,2*S,Nm)
        fe=ih_density(n1,w); fz=ih_density(2*n1,w)
        knots=w*np.arange(-n1,n1+1,2.0)
        # unconditional e law
        s.ue,s.uw=pieces(-S,S,knots); s.uw=s.uw*fe(s.ue); s.uw/=s.uw.sum()
        # conditional e|z=m, for each grid m
        s.ce=[];s.cw=[]
        for m in s.mg:
            lo=max(-S,m-S); hi=min(S,m+S)
            if hi-lo<1e-12: x=np.array([m/2]); wt=np.array([1.0])
            else:
                x,wt=pieces(lo,hi,np.concatenate([knots,m-knots])); wt=wt*fe(x)*fe(m-x)
                if wt.sum()<=0: x=np.array([m/2]); wt=np.array([1.0])
                wt=wt/wt.sum()
            s.ce.append(x); s.cw.append(wt)
        s.lens=np.array([len(x) for x in s.ce]); s.cef=np.concatenate(s.ce); s.cwf=np.concatenate(s.cw); s.idx=np.repeat(np.arange(Nm),s.lens)
        s.zd=fz(s.mg); s.zd/=np.trapezoid(s.zd,s.mg)
    def cond_exp(s,F,p):
        v=F(s.rho*(p+s.cef))*s.cwf; return np.bincount(s.idx,v,minlength=len(s.mg))
    def uncond(s,F,p): return (F(s.rho*(p+s.ue))*s.uw).sum()
    def stage(s,Pi,X,p,collect=False):
        a,mg,S=s.a,s.mg,s.S
        EPi=s.cond_exp(Pi,p); EX=s.cond_exp(X,p)
        Gm=EX+s.sig*EPi; Hm=s.sh*mg+Gm+(s.beta/s.kap)*EPi
        Hs=CubicSpline(mg,Hm); Gs=CubicSpline(mg,Gm); Hd=Hs.derivative(); Gd=Gs.derivative()
        Delta=mg+Gm-Hm
        rFI=lambda m:(Hs(m)+a*(m+Gs(m)))/(1+a)
        def rhs(r,mv):
            m=mv[0]; P=Hs(m)-r; Q=m+Gs(m)-r
            return [(P+a*Q)/(Hd(m)*P+a*Gd(m)*Q)]
        def run(m0,r0,direction,mstop):
            ev=lambda r,mv: mv[0]-mstop; ev.terminal=True
            sol=solve_ivp(rhs,[r0,r0+direction*1e3*S],[m0],events=ev,rtol=1e-10,atol=1e-12,max_step=0.02*S)
            return sol.t,sol.y[0]
        lo,hi=mg[0],mg[-1]
        if Delta.min()>0:
            rs,ms=run(lo+1e-9,rFI(lo+1e-9),+1,hi); kind='anchor_lo'
        elif Delta.max()<0:
            rs,ms=run(hi-1e-9,rFI(hi-1e-9),-1,lo); rs,ms=rs[::-1],ms[::-1]; kind='anchor_hi'
        else:
            i=np.where(np.diff(np.sign(Delta))!=0)[0][0]
            m0=brentq(lambda m: m+Gs(m)-Hs(m),mg[i],mg[i+1])
            B=float(Hd(m0)); C=float(Gd(m0)); D=B-C
            u=((2*D+a)+np.sqrt(a*(a+4*D*(1-D))))/(2*(1+a)); c=u+C
            h=1e-4*S; r0=float(Hs(m0))
            ru,mu=run(m0+h,r0+c*h,+1,hi); rd,md=run(m0-h,r0-c*h,-1,lo)
            rs=np.concatenate([rd[::-1],[r0],ru]); ms=np.concatenate([md[::-1],[m0],mu]); kind='through_zero'
        order=np.argsort(ms); ry=np.interp(mg,ms[order],rs[order])
        Piu=s.kap*np.trapezoid((Hm-ry)*s.zd,mg)
        Xu=np.trapezoid((Gm+s.sh*mg-ry)*s.zd,mg)
        if not collect: return Piu,Xu
        Dl=Hd(mg)-Gd(mg)
        return dict(kind=kind,Dmax=float(Dl.max()),Dmin=float(Dl.min()),Gpmin=float(Gd(mg).min()))
    def update(s,Piv,Xv):
        Pi=CubicSpline(s.pg,Piv); X=CubicSpline(s.pg,Xv)
        newP=np.zeros_like(Piv); newX=np.zeros_like(Xv)
        for j,p in enumerate(s.pg):
            Pbar=s.uncond(Pi,p); Xbar=s.uncond(X,p)
            Pic=s.beta*Pbar+s.kap*(Xbar+s.sig*Pbar+p); Xc=Xbar+s.sig*Pbar+p
            Piu,Xu=s.stage(Pi,X,p)
            newP[j]=s.q*Pic+(1-s.q)*Piu; newX[j]=s.q*Xc+(1-s.q)*Xu
        return newP,newX
def anderson(M,x0,mem=6,tol=1e-9,maxit=150,log=None):
    n=len(M.pg); x=x0.copy(); Xs=[]; Fs=[]
    for it in range(maxit):
        tP,tX=M.update(x[:n],x[n:]); fx=np.concatenate([tP,tX])-x; res=np.abs(fx).max()
        if log: log(it,res)
        if res<tol: return x,it,res
        Xs.append(x.copy()); Fs.append(fx.copy()); Xs=Xs[-mem:]; Fs=Fs[-mem:]
        if len(Fs)>1:
            dF=np.array([Fs[i+1]-Fs[i] for i in range(len(Fs)-1)]).T; dX=np.array([Xs[i+1]-Xs[i] for i in range(len(Xs)-1)]).T
            g,*_=np.linalg.lstsq(dF,fx,rcond=None); x=x+fx-(dX+dF)@g
        else: x=x+0.5*fx
    return x,maxit,res
