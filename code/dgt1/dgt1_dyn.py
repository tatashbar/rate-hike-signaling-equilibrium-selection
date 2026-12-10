# Dynamic fixed point of the computed model (e,nu~U[-1,1], s=1/2) with D1 stage play that is valid when the
# local slope D_l = H'-G' exceeds 1 at the zero point m0 of Delta = m+G-H.
# For D_l(m0)<1 we keep the paper's play (c+ curve through the singular point, a saddle).
# For D_l(m0)>1 the singular point is a node (when a>=4D(D-1)); the D1 play is the pair of full-information
# branches from the two ends, which enter the node (Prop. Dgt1R in the linear case). We integrate them inward.
import numpy as np, sys
sys.path.insert(0,'../project')
from scipy.interpolate import CubicSpline
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from r6_dyn import Model
class ModelD(Model):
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
        def run(m0,r0,rend,mstop):
            ev=lambda r,mv: mv[0]-mstop; ev.terminal=True
            sol=solve_ivp(rhs,[r0,rend],[m0],events=ev,rtol=1e-9,atol=1e-11,max_step=0.02)
            return sol.t,sol.y[0]
        node=False; Dm0=np.nan
        if Delta.min()>0:
            rs,ms=run(-2+1e-9,rFI(-2+1e-9),rFI(-2)+1e3,2.0); kind='anchor_lo'
        elif Delta.max()<0:
            rs,ms=run(2-1e-9,rFI(2-1e-9),rFI(2)-1e3,-2.0); rs,ms=rs[::-1],ms[::-1]; kind='anchor_hi'
        else:
            i=np.where(np.diff(np.sign(Delta))!=0)[0][0]
            m0=brentq(lambda m: m+Gs(m)-Hs(m),mg[i],mg[i+1])
            B=float(Hd(m0)); C=float(Gd(m0)); D=B-C; Dm0=D; r0=float(Hs(m0))
            if D<1:
                u=((2*D+a)+np.sqrt(a*(a+4*D*(1-D))))/(2*(1+a)); c=u+C; h=1e-4
                ru,mu=run(m0+h,r0+c*h,r0+1e3,2.0); rd,md=run(m0-h,r0-c*h,r0-1e3,-2.0)
                rs=np.concatenate([rd[::-1],[r0],ru]); ms=np.concatenate([md[::-1],[m0],mu]); kind='through_zero'
            else:
                if a<4*D*(D-1): raise RuntimeError('band regime at node: a<4D(D-1), D=%.4f'%D)
                eps=1e-9*(1+abs(r0))
                rl,ml=run(-2+1e-9,rFI(-2+1e-9),r0-eps,2.0)      # from lo, r rising to H(m0)
                rh,mh=run(2-1e-9,rFI(2-1e-9),r0+eps,-2.0)       # from hi, r falling to H(m0)
                if abs(ml[-1]-m0)>2e-3 or abs(mh[-1]-m0)>2e-3: raise RuntimeError('ends miss the node: %.4g %.4g vs %.4g'%(ml[-1],mh[-1],m0))
                rs=np.concatenate([rl,[r0],rh[::-1]]); ms=np.concatenate([ml,[m0],mh[::-1]]); kind='node_D>1'; node=True
        order=np.argsort(ms); ry=np.interp(mg,ms[order],rs[order])
        Piu=s.kap*np.sum((Hm-ry)*s.ydens)*(mg[1]-mg[0])
        Xu=np.sum((Gm+mg/2-ry)*s.ydens)*(mg[1]-mg[0])
        if not collect: return Piu,Xu
        if collect=='full': return dict(m=mg,r=ry,H=Hm,G=Gm,kind=kind,Dm0=Dm0,Hd=Hd,Gd=Gd,Hs=Hs,Gs=Gs)
        Dl=Hd(mg)-Gd(mg); rp=np.gradient(ry,mg); inner=(np.abs(mg)<1.98)
        bf=(rp-Hd(mg))[inner]                     # <0: a policy shock raises inflation (backfire)
        share=float(np.sum((bf<0)*s.ydens[inner])*(mg[1]-mg[0]))
        return dict(Piu=Piu,Xu=Xu,kind=kind,Dm0=Dm0,Dmax=Dl.max(),Dmin=Dl.min(),Gpmin=Gd(mg).min(),slack=bf.min(),bf_share=share,node=node)
