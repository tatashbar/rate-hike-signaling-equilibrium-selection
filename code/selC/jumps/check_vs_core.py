# Consistency check: the shape-II necessary condition (zeta=z2/|z1| <= Lambda and 1/zeta <= Lambda)
# against the sufficient D1 test for the backfiring-core profile (core_exact.margins).
import sys, numpy as np
sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from core_exact import margins
from threshold import T, Lam
rng=np.random.default_rng(int(sys.argv[1]) if len(sys.argv)>1 else 0)
N=int(sys.argv[2]) if len(sys.argv)>2 else 1500
npass=0; viol=0; below=0; passed=[]
for i in range(N):
    D=rng.uniform(0.005,0.95); a=10**rng.uniform(-1,1); CD=10**rng.uniform(-1,2); C=CD*D; B=D+C
    z1=-rng.uniform(0.05,0.9); z2=rng.uniform(0.05,0.9)
    try: m=margins(B,C,a,z1,z2,-1.0,1.0,nr=150,nz=801)
    except Exception: continue
    ok=all(v[0]>0 and v[1]>0 for v in m.values())
    nec = (z2/abs(z1)<=Lam(D,C,a)) and (abs(z1)/z2<=Lam(D,C,a))
    if CD<T(D,a): below+=1
    if ok:
        npass+=1; passed.append((CD,T(D,a),D,a,z1,z2))
        if not nec: viol+=1; print('VIOLATION',D,C,a,z1,z2,m)
print('draws %d, below-threshold draws %d, sufficient-test passes %d, passes violating the necessary condition %d'%(N,below,npass,viol))
if passed: print('min (C/D)/T among passes: %.3f'%min(p[0]/p[1] for p in passed))
