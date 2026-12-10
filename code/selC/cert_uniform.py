# Witness certificate for Example A (uniform prior). For each off-path rate in the two gaps:
# zR = type whose gain interval reaches furthest right (only weak gainer at m=R(zR) -> undeleted under D1 and D2),
# and Psi(zR) = max over all types of the gain at belief zR (need < 0).
import numpy as np, sys
from scipy.integrate import solve_ivp
B,C,a,z1,z2=[float(x) for x in sys.argv[1:6]]
lo,hi=-1.0,1.0; D=B-C
up=((2*D+a)+np.sqrt((2*D+a)**2-4*(1+a)*D*D))/(2*(1+a)); cp=C+up; K=a*(1-up)
L=lambda r,m,z:(B*m-r)**2+a*(z+C*m-r)**2
mp=(z1+z2)/2
A2=1+a; A1=-2*(B*mp+a*(z1+C*mp)); A0=(B*mp)**2+a*(z1+C*mp)**2-K*z1**2
rp=(-A1+np.sqrt(A1*A1-4*A2*A0))/(2*A2)
U2=L(rp,mp,z2); b1=-2*(B*z2+a*(1+C)*z2); b0=(B*z2)**2+a*((1+C)*z2)**2-U2
rb=(-b1+np.sqrt(b1*b1-4*A2*b0))/(2*A2)
f=lambda z,y:[(B*(B*z-y[0])+a*C*((1+C)*z-y[0]))/((B*z-y[0])+a*((1+C)*z-y[0]))]
sol=solve_ivp(f,[z2,hi],[rb],dense_output=True,rtol=1e-12,atol=1e-14)
zs=np.unique(np.r_[np.linspace(lo,hi,400001),z1,z2]); inn=(zs>=z1)&(zs<=z2); upz=zs>z2
rs=cp*zs; ms=zs.copy(); rs[inn]=rp; ms[inn]=mp; rs[upz]=sol.sol(zs[upz])[0]; U=L(rs,ms,zs)
print("c+=%.6f  pool [%.3f,%.3f] rate %.6f mean %.3f ; upper branch starts %.6f ; r(hi)=%.6f"%(cp,z1,z2,rp,mp,rb,rs[-1]))
k2=B*B+a*C*C; worst=-1; worstR=-1
for r in np.r_[cp*z1+(rp-cp*z1)*np.r_[1e-9,np.linspace(0,1,300)[1:-1],1-1e-9],rp+(rb-rp)*np.r_[1e-9,np.linspace(0,1,300)[1:-1],1-1e-9]]:
    c=((B+a*C)*r-a*C*zs)/k2; gam=U-a*(D*r-B*zs)**2/k2; ok=gam>0
    R=np.where(ok,c+np.sqrt(np.maximum(gam,0)/k2),-np.inf); i=np.argmax(R)
    psi=(U-L(r,zs[i],zs)).max()
    worst=max(worst,psi); worstR=max(worstR,R[i])
print("max over rates of Psi(zR) = %.4e (need <0); max R(zR) = %.4f (need < hi=1)"%(worst,worstR))
for r in [cp*z1+0.5*(rp-cp*z1), rp+0.5*(rb-rp)]:
    c=((B+a*C)*r-a*C*zs)/k2; gam=U-a*(D*r-B*zs)**2/k2; ok=gam>0
    R=np.where(ok,c+np.sqrt(np.maximum(gam,0)/k2),-np.inf); i=np.argmax(R)
    print(" r=%.5f: zR=%.4f, gain sets reach beliefs up to %.4f, max gain at belief zR = %.4e"%(r,zs[i],R[i],(U-L(r,zs[i],zs)).max()))
