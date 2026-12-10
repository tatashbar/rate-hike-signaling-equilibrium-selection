# Backfiring separating segment on [lo,z1] from r(lo)=s, pool [z1,z2] at belief mp (any prior), branch above z2.
import numpy as np, sys
sys.path.insert(0,__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..'))
from scipy.integrate import solve_ivp
from d1exact import d1_rate
def run(B,C,a,lo,hi,s,z1,z2,mp,verbose=True,n=3001,which=+1):
    cFI=(B+a*(1+C))/(1+a)
    L=lambda r,m,z:(B*m-r)**2+a*(z+C*m-r)**2
    f=lambda z,y:[(B*(B*z-y[0])+a*C*((1+C)*z-y[0]))/((B*z-y[0])+a*((1+C)*z-y[0]))]
    s1=solve_ivp(f,[lo,z1],[s],dense_output=True,rtol=1e-11,atol=1e-13)
    if s1.status!=0: return None
    r1=s1.y[0,-1]; U1=L(r1,z1,z1)
    A2=1+a; A1=-2*(B*mp+a*(z1+C*mp)); A0=(B*mp)**2+a*(z1+C*mp)**2-U1; dd=A1*A1-4*A2*A0
    if dd<0: return None
    rp=(-A1+np.sqrt(dd))/(2*A2)
    if rp<=r1: return None
    U2=L(rp,mp,z2)
    b1=-2*(B*z2+a*(1+C)*z2); b0=(B*z2)**2+a*((1+C)*z2)**2-U2; d2=b1*b1-4*A2*b0
    if d2<0: return None
    rb=(-b1+which*np.sqrt(d2))/(2*A2)
    if rb<=rp: return None
    s2=solve_ivp(f,[z2,hi],[rb],dense_output=True,rtol=1e-11,atol=1e-13)
    if s2.status!=0: return None
    zs=np.unique(np.r_[np.linspace(lo,hi,n),np.linspace(z1,z2,201)])
    rs=np.empty_like(zs); ms=zs.copy()
    a1=zs<z1; rs[a1]=s1.sol(zs[a1])[0]; inn=(zs>=z1)&(zs<=z2); rs[inn]=rp; ms[inn]=mp
    a2=zs>z2; rs[a2]=s2.sol(zs[a2])[0]
    U=L(rs,ms,zs)
    pairs=np.unique(np.c_[rs,ms],axis=0)
    icv=max((U-L(pairs[None,:,0],pairs[None,:,1],zs[:,None]).min(1)).max(),0)
    dr1=np.diff(rs[a1])/np.diff(zs[a1]); dr2=np.diff(rs[a2])/np.diff(zs[a2])
    off=np.r_[rs[0]-np.r_[1e-6,1e-3,1e-2,.1,.5,1,3],r1+(rp-r1)*np.r_[1e-7,np.linspace(0,1,50)[1:-1],1-1e-7],
              rp+(rb-rp)*np.r_[1e-7,np.linspace(0,1,50)[1:-1],1-1e-7],rs[-1]+np.r_[1e-6,1e-3,1e-2,.1,.5,1,3]]
    res=[d1_rate(B,C,a,zs,U,r,lo,hi) for r in off]
    d1=np.array([x['deterred'] for x in res])
    out=dict(r1=r1,rp=rp,rb=rb,dr1=(dr1.min(),dr1.max()),dr2min=dr2.min() if len(dr2) else np.nan,icv=icv,D1=d1.all(),nkill=(~d1).sum(),kill=np.round(off[~d1][:5],4))
    if verbose: print(out)
    return out
if __name__=="__main__":
    run(*[float(x) for x in sys.argv[1:10]])
