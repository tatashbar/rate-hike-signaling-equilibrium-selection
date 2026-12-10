import json,sys,numpy as np
sel=json.load(open(sys.argv[1])); tri=json.load(open(sys.argv[2]))
surv=[x for x in tri if x['outcome']=='survives' and x['sig'] in ('riley|pool|K1','pool|riley|K1')]
def L(B,C,a,r,m,z): return (B*m-r)**2+a*(z+C*m-r)**2
done=0
for s in surv:
    cand=[y for y in sel if y['seed']==s['seed'] and y['sig']==s['sig'] and all(abs(p.get('r',0)-q.get('r',0))<1e-12 for p,q in zip(y['pieces'],s['pieces']))]
    if not cand: continue
    y=cand[0]; B,C,a,lo,hi=y['B'],y['C'],y['a'],y['lo'],y['hi']; cFI=(B+a*(1+C))/(1+a)
    # on-path options: pool (r,m) and separating samples (rr, zz)
    opts=[]
    for p in y['full']:
        if 'zz' in p: opts+=list(zip(p['rr'],p['zz']))
        else: opts.append((p['r'],p['m']))
    opts=np.array(opts)
    zs=np.linspace(lo,hi,3001)
    U=np.min(L(B,C,a,opts[None,:,0],opts[None,:,1],zs[:,None]),axis=1)
    ms=np.linspace(lo,hi,3001)
    pool=[p for p in y['full'] if 'zz' not in p][0]
    end=hi if abs(pool['z1']-hi)<1e-12 else lo
    r=cFI*end; G=U[:,None]-L(B,C,a,r,ms[None,:],zs[:,None])
    ie=-1 if end==hi else 0; ge=G[ie]
    alive=[k for k in range(len(zs)) if k!=(len(zs)-1 if end==hi else 0) and (G[k]>=0).any() and not np.all(ge[G[k]>=0]>0)]
    print(s['seed'],s['sig'],'end %+.3f'%end,'other surviving types',len(alive),'end gain at own belief %.4f'%(ge[ie] if end==lo else ge[-1]), 'pool end type ownbelief gain', ge[0] if end==lo else ge[-1])
    done+=1
    if done>=6: break
