import json,sys
import numpy as np
surv=[]
for f in sys.argv[1:]:
    surv+=[x for x in json.load(open(f)) if x['outcome']=='survives']
def L(B,C,a,r,m,z): return (B*m-r)**2+a*(z+C*m-r)**2
from collections import Counter
res=Counter(); fails=[]
for i,x in enumerate(surv):
    B,C,a,lo,hi=x['B'],x['C'],x['a'],x['lo'],x['hi']; D=B-C; cFI=(B+a*(1+C))/(1+a); u0=cFI-C
    pools=[p for p in x['pieces'] if p['kind']=='pool']
    ws=[p['r']-C*p['m'] for p in pools]
    bad=False
    for p in pools:
        for end in ([hi] if abs(p['z1']-hi)<1e-12 else [])+([lo] if abs(p['z0']-lo)<1e-12 else []):
            U=L(B,C,a,p['r'],p['m'],end); thr=a*(D-1)**2*end**2/(1+a)
            w=p['r']-C*p['m']
            # sup/inf net rate over the profile: pools and separating stretches; separating net rates lie between pool net rates by monotonicity, end pool is extreme
            forced=(w<u0*hi) if end==hi else (w>u0*lo)
            if U-thr>1e-9 and forced: bad=True
    shape={'pool|riley|K1':'end','riley|pool|K1':'end','riley|riley|K1':'interior','pool|pool|K1':'full'}[x['sig']]
    res[(shape,bad)]+=1
    if bad: fails.append(x)
print(dict(res)); print('profiles failing at cFI*end:',sum(v for (s,b),v in res.items() if b))
# direct brute-force check on full pools: belief set after D1 at r=cFI*end
for x in fails:
    if x['sig']!='pool|pool|K1': continue
    B,C,a,lo,hi=x['B'],x['C'],x['a'],x['lo'],x['hi']; cFI=(B+a*(1+C))/(1+a)
    p=x['pieces'][0]; zs=np.linspace(lo,hi,4001); ms=np.linspace(lo,hi,4001)
    U=L(B,C,a,p['r'],p['m'],zs)
    for end in (lo,hi):
        r=cFI*end; G=U[:,None]-L(B,C,a,r,ms[None,:],zs[:,None])  # gain g_z(m)
        # D1: z deleted if {m: G_z>=0} subset {m: G_end>0}
        ge=G[-1] if end==hi else G[0]
        Wz=G>=0; alive=[k for k in range(len(zs)) if Wz[k].any() and not np.all(ge[Wz[k]]>0)]
        if end==hi: alive=[k for k in alive if k!=len(zs)-1]
        else: alive=[k for k in alive if k!=0]
        print(x['seed'],'end',end,'other types surviving D1:',len(alive),'end gain at own belief: %.4f'%(ge[-1] if end==hi else ge[0]))
