# Uniform prior: conventional below z1, pool [z1,z2] at the midpoint belief, local-IC branch above z2.
import numpy as np, sys
from scipy.integrate import solve_ivp
from d1exact import d1_rate,d2_rate
B,C,a,z1,z2=[float(x) for x in sys.argv[1:6]]
lo,hi=-1.0,1.0; D=B-C
up=((2*D+a)+np.sqrt((2*D+a)**2-4*(1+a)*D*D))/(2*(1+a)); cp=C+up; K=a*(1-up)
cFI=(B+a*(1+C))/(1+a)
L=lambda r,m,z:(B*m-r)**2+a*(z+C*m-r)**2
mp=(z1+z2)/2
# z1 indifferent: L(rp,mp,z1)=K z1^2 -> quadratic in rp; take root with cp*z1<rp
A2=1+a; A1=-2*(B*mp+a*(z1+C*mp)); A0=(B*mp)**2+a*(z1+C*mp)**2-K*z1**2
disc=A1*A1-4*A2*A0
if disc<0: print("no rp"); sys.exit()
rps=[(-A1-np.sqrt(disc))/(2*A2),(-A1+np.sqrt(disc))/(2*A2)]
for rp in rps:
    if rp<=cp*z1: continue
    U2=L(rp,mp,z2)
    # larger root of L(r,z2,z2)=U2
    b1=-2*(B*z2+a*(1+C)*z2); b0=(B*z2)**2+a*((1+C)*z2)**2-U2; dd=b1*b1-4*A2*b0
    if dd<0: print("rp",rp,"no rb"); continue
    rb=(-b1+np.sqrt(dd))/(2*A2)
    print("rp %.6f rb %.6f  cp*z1 %.6f cp*z2 %.6f FI(z2) %.6f"%(rp,rb,cp*z1,cp*z2,cFI*z2))
    if rb<=rp: print("rb<=rp"); continue
    f=lambda z,y:[(B*(B*z-y[0])+a*C*((1+C)*z-y[0]))/((B*z-y[0])+a*((1+C)*z-y[0]))]
    sol=solve_ivp(f,[z2,hi],[rb],dense_output=True,rtol=1e-11,atol=1e-13)
    zs=np.unique(np.r_[np.linspace(lo,hi,8001),np.linspace(z1,z2,801)])
    rs=cp*zs; ms=zs.copy(); inn=(zs>=z1)&(zs<=z2); rs[inn]=rp; ms[inn]=mp
    upz=zs>z2; rs[upz]=sol.sol(zs[upz])[0]
    U=L(rs,ms,zs)
    dr=np.diff(rs[upz])/np.diff(zs[upz]); print("upper r' min %.4f (C=%.3f); r(hi) %.4f vs FI %.4f"%(dr.min(),C,rs[-1],cFI))
    pairs=np.unique(np.c_[rs,ms],axis=0)
    icv=(U-L(pairs[None,:,0],pairs[None,:,1],zs[:,None]).min(1)).max(); print("on-path IC viol %.2e"%icv)
    off=np.r_[cp*z1+(rp-cp*z1)*np.r_[1e-7,np.linspace(0,1,80)[1:-1],1-1e-7],rp+(rb-rp)*np.r_[1e-7,np.linspace(0,1,80)[1:-1],1-1e-7],
              rs[-1]+np.r_[1e-6,1e-3,0.01,0.1,0.5,1],-cp-np.r_[1e-6,1e-3,0.01,0.1,0.5,1]]
    d1=[d1_rate(B,C,a,zs,U,r,lo,hi)['deterred'] for r in off]
    d2=[d2_rate(B,C,a,zs,U,r,lo,hi)['deterred'] for r in off]
    print("D1 survives:",all(d1),"D2 survives:",all(d2),"| killing D1 rates:",np.round(off[~np.array(d1)][:5],5))
