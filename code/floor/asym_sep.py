# Regime (ii) (no linear root), C=0: an increasing separating profile that passes through (0,K), K>0,
# starts at full information at lo and ends with u(hi)>=D at hi. Closed-form u-parametrization, then a
# brute-force PBE and D1 check. Also the ratio z(u=D)/|lo| on a grid of regime (ii).
import numpy as np
def setup(D,a):
    u0=(D+a)/(1+a); h=(2*D+a)/(2*(1+a)); k=np.sqrt(a*(4*D*(D-1)-a))/(2*(1+a)); g=a/(2*(1+a)*k)
    G=lambda u: -0.5*np.log((u-h)**2+k*k)+g*np.arctan((u-h)/k)   # antiderivative of e/n
    return u0,G,g*np.pi/2
def profile(D,a,lo,hi,types):
    u0,G,s=setup(D,a)
    lnK=np.log(-lo)-G(u0)-s                 # |z||u| -> K as u -> -inf on the negative side
    cpos=lnK-s                               # ln z = cpos + G(u) on the positive side (z u -> K as u -> inf)
    def inv(target,lo_u,hi_u,incr):
        L_,H_=np.full_like(target,lo_u),np.full_like(target,hi_u)
        for _ in range(200):
            M_=0.5*(L_+H_); v=G(M_)
            go_up=(v<target) if incr else (v>target)
            L_=np.where(go_up,M_,L_); H_=np.where(go_up,H_,M_)
        return 0.5*(L_+H_)
    r=np.empty_like(types)
    neg=types<0; pos=types>0
    un=inv(np.log(-types[neg])-np.log(-lo)+G(u0),-1e13,u0,True); r[neg]=un*types[neg]
    up=inv(np.log(types[pos])-cpos,u0,1e13,False); r[pos]=up*types[pos]
    r[~(neg|pos)]=np.exp(lnK)
    zD=np.exp(cpos+G(D))
    return r,np.exp(lnK),zD,u0
D,a=1.4,0.5; B=D; lo,hi=-1.0,0.15
types=np.linspace(lo,hi,6001)
rr,K,zD,u0=profile(D,a,lo,hi,types)
print(f"D={D} a={a} support [{lo},{hi}]: K={K:.6f}, z at u=D: {zD:.4f}, r(lo)-FI(lo)={rr[0]-u0*lo:.1e}, u(hi)={rr[-1]/hi:.4f} (>= D={D}), increasing {np.all(np.diff(rr)>0)}")
L=lambda r,m,z:(B*m-r)**2+a*(z-r)**2
U=L(rr,types,types)
won=max((U-L(rr[j],types[j],types)).max() for j in range(len(types)))
offr=np.concatenate([np.linspace(rr[-1]+1e-6,rr[-1]+3,400),np.linspace(rr[0]-3,rr[0]-1e-6,400)])
woff=max((U-L(r,hi if r>rr[-1] else lo,types)).max() for r in offr)
Ut=U-a*types**2
surv=all(types[np.argmax(Ut+2*a*types*r)]==(types[-1] if r>rr[-1] else types[0]) for r in offr)
d=np.gradient(rr,types)
print(f"  on-path gain {won:.1e}, off-path gain {woff:.1e}, D1 survivor is the end type: {surv}; share of types with r'<B (backfire): {np.mean(d<B):.3f}")
mx=0;cnt=0
for D_ in np.linspace(1.02,3.0,60):
    for a_ in np.linspace(max(D_*(D_-2),0)+1e-4,4*D_*(D_-1)-1e-4,60):
        _,_,zD_,_=profile(D_,a_,-1.0,1.0,np.array([0.5])); cnt+=1; mx=max(mx,zD_)
print(f"regime (ii) grid, {cnt} points: max z(u=D)/|lo| = {mx:.4f} (a separating D1 play of this form needs hi <= this)")
