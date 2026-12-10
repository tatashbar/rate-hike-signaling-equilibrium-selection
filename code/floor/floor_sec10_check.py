"""Checks of THEOREM_floor.md section 10: Theorem F5 profile (IC, D1 above range, r' vs B), Lemma 10.2 pool-gap-pool, 10.2(c) edge."""
import numpy as np
from scipy.integrate import solve_ivp
def cc(B,a): return ((2*B+a)+np.sqrt((2*B+a)**2-4*(1+a)*B*B))/(2*(1+a))
lo,hi=-1.0,1.0
for B,a in [(0.5,1),(0.3,1),(0.8,1),(0.5,4),(0.5,0.25)]:
    c=cc(B,a); um=B*B/((1+a)*c); FI=lambda z:(B+a)*z/(1+a)
    for rl in [um*lo*0.999,um*lo*0.5,0.0,0.2]:
        f=lambda z,r:[B*(r[0]-B*z)/((1+a)*(r[0]-FI(z)))]
        s=solve_ivp(f,(lo,hi),[rl],rtol=1e-12,atol=1e-14,dense_output=True)
        if not s.success: print(B,a,rl,'solver fail'); continue
        Z=np.linspace(lo,hi,6001); R=s.sol(Z)[0]; Rp=np.array([f(z,[r])[0] for z,r in zip(Z,R)])
        L=lambda r,m,z:(B*m-r)**2+a*(z-r)**2; U=L(R,Z,Z)
        ic=max(np.max(U[i]-L(R,Z,Z[i])) for i in range(0,6001,10))
        dev=max(np.max(U-L(r,hi,Z)) for r in np.linspace(R[-1],R[-1]+3,300)[1:])
        mono=np.all(np.diff(R)>0)
        print(f'B={B} a={a} rl={rl:+.4f} (u-lo={um*lo:+.4f}): IC {ic:.1e}, above-range best gain {dev:.1e}, increasing {mono}, r(0)={s.sol(0)[0]:.4f}, r(hi)-c hi={R[-1]-c*hi:+.4f}, min r\'={Rp.min():.3f} (B={B}) backfire share={np.mean(Rp<B):.2f}')
    # just below u- lo: does the solution hit r=Bz?
    rl=um*lo*1.01
    f=lambda z,r:[B*(r[0]-B*z)/((1+a)*(r[0]-FI(z)))]
    ev=lambda z,r:r[0]-B*z; ev.terminal=True
    s=solve_ivp(f,(lo,0),[rl],rtol=1e-12,atol=1e-14,events=ev)
    print(f'   rl=1.01*u-lo: hits r=Bz at z={s.t_events[0]}')
# Lemma 10.2 pool-gap-pool: random
rng=np.random.default_rng(1); viol=0; n=0
for _ in range(400000):
    B=rng.uniform(.01,.99); a=rng.uniform(.01,20); za=-rng.uniform(.01,1); m2=za-rng.uniform(0,2); m1=za+rng.uniform(1e-6,3)
    lo_r=(B+a)*za/(1+a); up_r=B*(za+m2)/2
    if lo_r>up_r: continue
    r2=rng.uniform(lo_r,up_r); n+=1
    L2=(B*m2-r2)**2+a*(za-r2)**2
    rs=r2+np.r_[0,np.geomspace(1e-9,10,400)]; g=(B*m1-rs)**2+a*(za-rs)**2-L2
    rstar=(B*m1+a*za)/(1+a); 
    if rstar>r2: g=np.r_[g,(B*m1-rstar)**2+a*(za-rstar)**2-L2]
    if g.min()<=0: viol+=1
print('pool-gap-pool: draws',n,'violations',viol)
# 10.2(c) edge: lower hawkish stretch ending exactly at FI(z_a), upper pool mean m1>z_a: L(r1,m1,za) > F*(za) for all r1?
viol=0
for _ in range(200000):
    B=rng.uniform(.01,.99); a=rng.uniform(.01,20); za=-rng.uniform(.01,1); m1=za+rng.uniform(1e-6,3)
    Fstar=a*(1-B)**2*za*za/(1+a); minL=a*(B*m1-za)**2/(1+a)
    if minL<=Fstar: viol+=1
print('edge case (stretch ending at FI then pool): violations',viol)
