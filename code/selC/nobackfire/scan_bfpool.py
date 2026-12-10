import numpy as np, sys
from bf_pool import run
rng=np.random.default_rng(int(sys.argv[1]) if len(sys.argv)>1 else 0)
cand=0; ic=0; ok=0
for t in range(1500):
    B=rng.uniform(.1,.95); C=rng.uniform(0.02,B-0.02); a=np.exp(rng.uniform(np.log(.05),np.log(5)))
    lo=rng.choice([0.1,0.3,-1.0]); hi=1.0
    # start in backfire region P>0,Q>0: r < min(B,1+C)*lo
    s=min(B,1+C)*lo-rng.uniform(0,.3)*abs(lo)
    z1=rng.uniform(lo+.05,.9); z2=min(z1+rng.uniform(.005,.4),.98); mp=rng.uniform(z1,z2)
    try: o=run(B,C,a,lo,hi,s,z1,z2,mp,verbose=False,n=1201)
    except Exception: continue
    if o is None: continue
    cand+=1
    if o['icv']<1e-9 and o['dr1'][0]>=C-1e-9:
        ic+=1
        if o['D1']: ok+=1; print("SURVIVES",B,C,a,lo,s,z1,z2,mp,o,flush=True)
print("cand",cand,"IC",ic,"D1",ok,flush=True)
