import sys, numpy as np
sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from core_exact import margins
from threshold_exact import upper_ok
rng=np.random.default_rng(int(sys.argv[1])); N=int(sys.argv[2]); npass=viol=0; worst=[]
for i in range(N):
    D=rng.uniform(0.005,0.95); a=10**rng.uniform(-1,1); C=10**rng.uniform(-1,2)*D; B=D+C
    z1=-rng.uniform(0.05,0.9); z2=rng.uniform(0.05,0.9)
    m=margins(B,C,a,z1,z2,-1.0,1.0,nr=150,nz=801)
    if all(v[0]>0 and v[1]>0 for v in m.values()):
        npass+=1; zeta=z2/abs(z1)
        if not (upper_ok(zeta,D,C,a) and upper_ok(1/zeta,D,C,a)): viol+=1; print('VIOL',D,C,a,z1,z2)
print('passes %d, violating exact-core necessary condition %d'%(npass,viol))
