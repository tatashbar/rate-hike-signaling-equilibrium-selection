# Exact-ish diagnosis of a c-ray-subcase candidate: payoffs computed exactly per type, deviations on fine grids.
import numpy as np, sys
from scipy.integrate import solve_ivp
from n6lib import L,ode,B,a,lo,hi,c,roots
K=(B-c)**2+a*(1-c)**2
rl,za,z0,r1=[float(x) for x in sys.argv[1:5]]
s=solve_ivp(ode,(lo,0),[rl],dense_output=True,rtol=1e-12,atol=1e-14,max_step=1e-4)
m1=(za+z0)/2; r2=s.sol(za)[0]
print('check za indiff', L(r1,m1,za)-L(r2,za,za), ' z0 indiff', L(r1,m1,z0)-K*z0*z0, ' r1<=cz0', r1<=c*z0)
types=np.concatenate([np.linspace(lo,hi,20001),[za,z0]])
def U(z):
    if z<=za: rz=s.sol(z)[0]; return L(rz,z,z)
    if z<=z0: return L(r1,m1,z)
    return K*z*z
u=np.array([U(z) for z in types])
devs=[(s.sol(z)[0],z,'stretch') for z in np.linspace(lo,za,3000)]+[(r1,m1,'pool')]+[(c*z,z,'ray') for z in np.linspace(z0,hi,3000)]
for r in np.concatenate([np.linspace(r2,r1,500)[1:-1],np.linspace(r1,c*z0,500)[1:-1],np.linspace(c*hi,c*hi+2,300)[1:]]):
    devs.append((r,types[np.argmax(u-a*(types-r)**2)],'gap'))
best=(-1,)
for r,m,lab in devs:
    g=u-L(r,m,types); i=np.argmax(g)
    if g[i]>best[0]: best=(g[i],types[i],r,m,lab)
print('max gain %.3e by type %.5f at r=%.5f belief %.5f (%s)'%best)
