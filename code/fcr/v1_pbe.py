# Checks of points A and B (C = 0 stage game). Float, brute force on grids.
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
def L(r,m,z,B,a): return (B*m-r)**2+a*(z-r)**2
def u_minus(B,a): return ((2*B+a)-np.sqrt(a*(a+4*B*(1-B))))/(2*(1+a))
# ---- B: backfiring linear root on [-M,M]
def lin_pbe_brute(B,a,lo=-1.,hi=1.,nr=1500,nm=81,nz=201):
    c=u_minus(B,a); K=a*(1-c); zs=np.linspace(lo,hi,nz); U=K*zs**2; ms=np.linspace(lo,hi,nm)
    worst=np.inf
    for r in np.r_[np.linspace(c*hi+1e-9,3*hi+3,nr),np.linspace(c*lo-1e-9,3*lo-3,nr)]:
        # deterred iff exists m with min_z (L-U) >= 0
        g=np.max([np.min(L(r,m,zs,B,a)-U) for m in ms]); worst=min(worst,g)
    return worst
def lin_pbe_closed(B,a):
    u=u_minus(B,a); return ((a-B)/(1+a)<=u) or ((1+B)**2>=(1+a)*(1-u))
print('B: backfiring linear root on [-1,1]: brute-force worst deterrence margin vs closed-form condition')
for B,a in [(0.5,1),(0.5,1.4),(0.5,1.5),(0.5,1.56),(0.5,2),(0.5,4),(0.6,0.5),(0.6,1.9),(0.6,2.0),(0.3,0.8),(0.3,0.85),(0.8,2.8),(0.8,3.0)]:
    w=lin_pbe_brute(B,a); print('  B=%.2f a=%.2f  brute margin %+.5f -> PBE %s ; closed form %s'%(B,a,w,w>=-1e-9,lin_pbe_closed(B,a)))
for B in (0.3,0.5,0.6,0.8):
    f=lambda a:(1+B)**2-(1+a)*(1-u_minus(B,a))
    print('  threshold a*(B=%.1f) = %.4f'%(B,brentq(f,B+1e-9,50)))
# numbers for the example B=1/2, a=4, M=1
B,a=0.5,4.; c=u_minus(B,a); print('  B=1/2,a=4: c_-=%.5f, U(1)=%.4f, max over m of L(0.7,m,1)=%.4f'%(c,a*(1-c),max(L(0.7,-1,1,B,a),L(0.7,1,1,B,a))))
# Remark NS example
B,a=0.6,0.5; u=u_minus(B,a); print('  Remark NS B=0.6,a=0.5: u_-=%.4f, (a-B)/(1+a)=%.4f <= u_- : %s; output-forecast response per unit rate k-1 = B/c-1 = %.4f; conventional %.4f'%(u,(a-B)/(1+a),(a-B)/(1+a)<=u,B/u-1,B/(((2*B+a)+np.sqrt(a*(a+4*B*(1-B))))/(2*(1+a)))-1))
# ---- A: separating local-IC profiles with lo>0 that start below r_FI
def profile(B,a,lo,hi,r0,n=400):
    f=lambda z,r: B*(B*z-r)/((B+a)*z-(1+a)*r)
    s=solve_ivp(f,(lo,hi),[r0],rtol=1e-10,atol=1e-12,dense_output=True,max_step=(hi-lo)/200)
    if s.status!=0: return None
    zs=np.linspace(lo,hi,n); return zs,s.sol(zs)[0]
def sep_pbe_margin(B,a,lo,hi,zs,rs,nm=61,nr=400):
    U=L(rs,zs,zs,B,a); ms=np.linspace(lo,hi,nm)
    # on-path: global IC (no type gains by mimicking another on-path rate)
    ic=min(np.min(L(rs[j],zs[j],zs,B,a)-U) for j in range(0,len(zs),4))
    worst=np.inf
    span=hi-lo
    for r in np.r_[np.linspace(rs[-1]+1e-9,rs[-1]+3*span+2,nr),np.linspace(rs[0]-1e-9,rs[0]-3*span-2,nr)]:
        g=max(np.min(L(r,m,zs,B,a)-U) for m in ms); worst=min(worst,g)
    return ic,worst
print('A: increasing separating local-IC profiles with lo>0, starting below r_FI(lo)')
for B,a,lo,hi in [(0.5,0.2,0.2,1.0),(0.5,4,1,2),(0.5,3,0.05,1),(0.5,1,0.2,1),(0.8,0.5,0.2,1)]:
    cfi=(B+a)/(1+a); npbe=0; nb=0; best=-np.inf; ex=None
    for r0 in np.linspace(-0.5*lo,cfi*lo*(1-1e-3),120):
        p=profile(B,a,lo,hi,r0)
        if p is None: continue
        zs,rs=p; d=np.gradient(rs,zs)
        if not (np.all(d>0) and np.all(d<B)): continue
        nb+=1; ic,w=sep_pbe_margin(B,a,lo,hi,zs,rs)
        if ic>=-1e-9 and w>=-1e-9: npbe+=1; ex=ex or (r0,rs[-1])
        best=max(best,min(ic,w))
    print('  B=%.2f a=%.2f I=[%.2f,%.2f]: %d increasing profiles backfiring on all of I; %d PBE; best margin %+.5f %s'%(B,a,lo,hi,nb,npbe,best,('e.g. r(lo)=%.4f r(hi)=%.4f'%ex) if ex else ''))
    hyp=(B<=0.5) and ((1+a)*(1-B)**2>=1); print('     hypothesis C=0,B<=1/2,(1+a)(1-B)^2>=1 holds: %s'%hyp)
