# Check of Examples A and B: a PBE that is not conventional,
# whose off-path beliefs are supported by a witness type that survives D1 and D2.
# Usage: python3 -I indep_check.py B C a z1 z2
import sys, numpy as np
from scipy.integrate import solve_ivp
B,C,a,z1,z2=[float(v) for v in sys.argv[1:6]]
lo,hi=-1.0,1.0; D=B-C
u=((2*D+a)+np.sqrt(a*(a+4*D*(1-D))))/(2*(1+a)); c=C+u; K=a*(1-u)
assert abs((1+a)*u*u-(2*D+a)*u+D*D)<1e-14
def L(r,m,z): return (B*m-r)**2+a*(z+C*m-r)**2
mp=0.5*(z1+z2)                         # uniform prior: posterior mean of the pool
def roots(A2,A1,A0):
    d=A1*A1-4*A2*A0; assert d>=0; s=np.sqrt(d); return (-A1-s)/(2*A2),(-A1+s)/(2*A2)
# z1 indifferent between its conventional pair and the pool: L(rp,mp,z1)=K z1^2 (larger root)
rp=roots(1+a,-2*(B*mp+a*(z1+C*mp)),(B*mp)**2+a*(z1+C*mp)**2-K*z1**2)[1]
# z2 indifferent between the pool and the branch start (rb, belief z2) (larger root)
Up2=L(rp,mp,z2)
rb=roots(1+a,-2*z2*(B+a*(1+C)),z2*z2*(B*B+a*(1+C)**2)-Up2)[1]
# separating branch in net-rate form w=r-Cz: w'=D(Dz-w)/((D+a)z-(1+a)w)
f=lambda zz,wv:[D*(D*zz-wv[0])/((D+a)*zz-(1+a)*wv[0])]
sol=solve_ivp(f,[z2,hi],[rb-C*z2],method='DOP853',dense_output=True,rtol=1e-13,atol=1e-15)
assert sol.status==0
N=200001
zs=np.unique(np.r_[np.linspace(lo,hi,N),np.linspace(z1,z2,20001)])
conv=zs<z1; pool=(zs>=z1)&(zs<=z2); br=zs>z2
rs=np.empty_like(zs); ms=zs.copy()
rs[conv]=c*zs[conv]; rs[pool]=rp; ms[pool]=mp; rs[br]=sol.sol(zs[br])[0]+C*zs[br]
U=L(rs,ms,zs)
print(f"B={B} C={C} a={a} D={D:.3f}  u+={u:.6f} c+={c:.6f}")
print(f"pool [{z1},{z2}] rate r_p={rp:.7f} posterior {mp}; branch start r_b={rb:.7f}; r(hi)={rs[-1]:.7f}")
dr=np.diff(rs[br])/np.diff(zs[br]); print(f"branch slope r' in [{dr.min():.4f},{dr.max():.4f}] (need >= C for global IC)")
# on-path IC: U(z)-a z^2 = min over on-path pairs of phi(w,m)-2 a z w  (affine in z)
pairs=np.unique(np.c_[rs,ms],axis=0)
pw=pairs[:,0]-C*pairs[:,1]; phi=(D*pairs[:,1]-pw)**2+a*pw**2
Ut=U-a*zs**2; viol=-np.inf
sub=np.unique(np.r_[np.arange(0,len(zs),10),np.where(pool)[0][::20],len(zs)-1])   # ~22k types vs all pairs
for j in range(0,len(sub),200):
    ii=sub[j:j+200]
    blk=phi[None,:]-2*a*zs[ii,None]*pw[None,:]
    viol=max(viol,(Ut[ii]-blk.min(1)).max())
print(f"on-path IC: max (U(z) - best on-path loss) = {viol:.2e}  (<=0 up to rounding)")
k2=B*B+a*C*C
def intervals(r):
    cen=((B+a*C)*r-a*C*zs)/k2; gam=U-a*(D*r-B*zs)**2/k2
    rho=np.sqrt(np.maximum(gam,0)/k2); return cen,gam,rho
def witness(r):
    cen,gam,rho=intervals(r); ok=gam>=0
    if not ok.any(): return None
    R=np.where(ok,cen+rho,-np.inf); i=np.argmax(R)
    psi=(U-L(r,zs[i],zs)).max()          # best gain of any type at belief z_R
    return zs[i],R[i],psi
worstpsi=-np.inf; worstR=-np.inf; zrange=[np.inf,-np.inf]
gaps=[(c*z1,rp),(rp,rb)]
for (g0,g1) in gaps:
    for t in np.r_[1e-10,1e-6,np.linspace(0,1,401)[1:-1],1-1e-6,1-1e-10]:
        rr=g0+t*(g1-g0); wv=witness(rr)
        if wv is None: continue
        zr,R,psi=wv; worstpsi=max(worstpsi,psi); worstR=max(worstR,R)
        zrange=[min(zrange[0],zr),max(zrange[1],zr)]
print(f"gaps ({c*z1:.6f},{rp:.6f}) and ({rp:.6f},{rb:.6f}): witness types z_R in [{zrange[0]:.4f},{zrange[1]:.4f}],"
      f" max right end R = {worstR:.4f} (<hi=1), max gain of any type at belief z_R = {worstpsi:.4e} (<0)")
# rates outside the on-path range: best gain over all types and all beliefs in I (exact in m)
def best_gain_any_belief(r):
    cen,gam,rho=intervals(r); mstar=np.clip(cen,lo,hi)
    return (U-L(r,mstar,zs)).max()
out=max(best_gain_any_belief(rr) for rr in np.r_[rs.max()+np.r_[1e-10,1e-6,1e-3,1e-2,.1,.5,1,3,10],rs.min()-np.r_[1e-10,1e-6,1e-3,1e-2,.1,.5,1,3,10]])
print(f"outside the range: max over types and all beliefs of the gain = {out:.3e} (<=0: deterred under any belief)")
# gap formula at the midpoint of the lower gap (conventional types only)
rmid=0.5*(c*z1+rp); y=rmid/c; b=(1+a)*u-D-a; den=D*D+C*((1+a)*u-a)
xbar=2*b*u*y/den; zRf=y*D*D*c/(u*den)
zr,R,psi=witness(rmid)
print(f"midpoint of lower gap: y={y:.4f}; formula R=y+xbar={y+xbar:.4f}, z_R={zRf:.4f}; numerical R={R:.4f}, z_R={zr:.4f}")
# inflation P = Bm - r along the profile
P=B*ms-rs
dP=np.diff(P)
print(f"P at z1-: {B*z1-c*z1:.4f}, in pool: {B*mp-rp:.4f}, at z2+: {B*z2-rb:.4f};"
      f" max increase of P between adjacent types = {dP.max():.2e} (<=0: no backfire)")
