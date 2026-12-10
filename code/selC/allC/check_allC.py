# Theorem (all C>0): conventional outside [y-e,y+e], pool inside with w_p=u*y, m_p from the indifference of both ends.
# Checks the closed forms, on-path IC, and exact D1/D2 at gap rates and beyond the range.
import numpy as np, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from d1exact import d1_rate,d2_rate
def check(B,C,a,y,e,lo=-1.,hi=1.,n=4001):
    D=B-C; u=((2*D+a)+np.sqrt((2*D+a)**2-4*(1+a)*D*D))/(2*(1+a)); c=C+u; K=a*(1-u); b=(1+a)*u-D-a
    den=D*D+C*((1+a)*u-a); xi=2*b*u/den; zeta=D*D*c/(u*den)
    L=lambda r,m,z:(B*m-r)**2+a*(z+C*m-r)**2
    z1,z2=y-e,y+e; s=y; wp=u*s
    rad=a*u*(z1*z2-u*s*s)
    if rad<0: return dict(ok=False,why='no real m_p')
    mp=(wp-np.sqrt(rad))/D; rp=wp+C*mp
    k1=a*u/(2*D*(u-D))
    zs=np.unique(np.r_[np.linspace(lo,hi,n),np.linspace(z1,z2,201)])
    rs=c*zs; ms=zs.copy(); inn=(zs>=z1)&(zs<=z2); rs[inn]=rp; ms[inn]=mp
    U=L(rs,ms,zs)
    pairs=np.unique(np.c_[rs,ms],axis=0)
    icv=(U-L(pairs[None,:,0],pairs[None,:,1],zs[:,None]).min(1)).max()
    gaps=np.r_[c*z1+(rp-c*z1)*np.r_[1e-9,np.linspace(0,1,30)[1:-1],1-1e-9],rp+(c*z2-rp)*np.r_[1e-9,np.linspace(0,1,30)[1:-1],1-1e-9]]
    beyond=np.r_[c*hi+np.r_[1e-9,1e-3,.1,1],c*lo-np.r_[1e-9,1e-3,.1,1]]
    d1=all(d1_rate(B,C,a,zs,U,r,lo,hi)['deterred'] for r in np.r_[gaps,beyond])
    d2=all(d2_rate(B,C,a,zs,U,r,lo,hi)['deterred'] for r in np.r_[gaps,beyond])
    # witness margin at gap rates: belief z_R(y')=zeta*y', max over types of gain there
    marg=max((U-L(r,zeta*r/c,zs)).max() for r in gaps)
    return dict(u=u,xi=xi,zeta=zeta,mp=mp,mp_pred=y+k1*e*e/y,in_pool=z1<mp<z2,rp=rp,icv=icv,R_max=(1+xi)*z2,zR_min=zeta*z1,
                witness_margin=marg,D1=d1,D2=d2)
if __name__=="__main__":
    for (B,C,a) in [(.5,.3,1),(.5,.1,1),(.5,.001,1),(.5,.45,1),(.9,.2,.1),(.3,.05,5),(.7,.6,20),(.2,.19,.05)]:
        D=B-C; u=((2*D+a)+np.sqrt((2*D+a)**2-4*(1+a)*D*D))/(2*(1+a)); b=(1+a)*u-D-a
        xi=2*b*u/(D*D+C*((1+a)*u-a)); y=0.5/(1+xi); e=min(.02*y,.01)
        r=check(B,C,a,y,e)
        print((B,C,a),"y=%.4f e=%.4g"%(y,e),{k:(round(float(v),6) if not isinstance(v,(bool,np.bool_)) else bool(v)) for k,v in r.items()},flush=True)
