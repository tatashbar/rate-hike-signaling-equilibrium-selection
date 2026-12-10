# Gap region search (uniform [-1,1]): dovish branch from (lo,r_l) up to z_a, gap, pool [z_a,z_0] at r_1, gap,
# then separating branch from (z_0,s_0) to hi (z_0>=0: any s_0>FI; z_0<0: must be the c-ray), or pool to hi.
import numpy as np, sys
from scipy.integrate import solve_ivp
from f2 import up
lo,hi=-1.,1.
B,a=0.5,1.0; c=up(B,a); um=B*B/((1+a)*c)
L=lambda r,m,z:(B*m-r)**2+a*(z-r)**2
FI=lambda z:(B+a)*z/(1+a)
ode=lambda z,r:[B*(r[0]-B*z)/((1+a)*r[0]-(B+a)*z)]
def roots(m,z,U):  # r with L(r,m,z)=U
    A=1+a; b=-2*(B*m+a*z); C=(B*m)**2+a*z*z-U; d=b*b-4*A*C
    return [] if d<0 else [(-b-np.sqrt(d))/(2*A),(-b+np.sqrt(d))/(2*A)]
def fullcheck(pieces):
    # pieces: list of ('br',zgrid,rgrid) or ('pool',z1,z2,r)
    types=np.linspace(lo,hi,1601); Ut=np.empty_like(types); onp=[]
    for p in pieces:
        if p[0]=='br':
            zg,rg=p[1],p[2]; sel=(types>=zg[0])&(types<=zg[-1]); Ut[sel]=L(np.interp(types[sel],zg,rg),types[sel],types[sel])
            onp+= list(zip(rg[::4],zg[::4]))
        else:
            _,z1,z2,r=p; sel=(types>=z1)&(types<=z2); Ut[sel]=L(r,(z1+z2)/2,types[sel]); onp.append((r,(z1+z2)/2))
    worst=max((Ut-L(r,m,types)).max() for r,m in onp)
    rmax=max(r for r,_ in onp); onr=np.array(sorted(r for r,_ in onp))
    for r in np.linspace(pieces[0][2][0] if pieces[0][0]=='br' else pieces[0][3],rmax+2,3000):
        if np.min(abs(onr-r))<2e-3: continue
        m=types[np.argmax(Ut-a*(types-r)**2)]; worst=max(worst,(Ut-L(r,m,types)).max())
    return worst
