import sys, json, numpy as np
import os as _os; _HERE = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), 'search'); sys.path.insert(0, _HERE)
import bandlib as bl, gen2, itlib
recs=[]
for R in ['cpool','fullpool','any']:
    recs += [r for r in json.load(open(_os.path.join(_HERE, f'search2_{R}.json'))) if r['status']=='iter-fail']
r=[x for x in recs if x['seed']==1000016][0]
g=bl.G(r['B'],r['C'],r['a']); lo,hi=r['lo'],1.0
pools=[p for p in r['pieces'] if p[0]=='pool']; (_,za,zb,rA,mA),(_,zc,zd,rB,mB)=pools
low,root,up=r['name'][6:-1].split(',')
Ps=gen2.two_pool(g,lo,hi,rA,mA,rB,mB,zc,root,low,up,bl.gamma(g,hi),bl.gamma(g,lo))
P=min(Ps,key=lambda P: sum(abs(a-b) for a,b in zip([p[1] for p in P.pieces],[p[1] for p in r['pieces']])))
print('pieces',[(p[0],p[1],p[2]) for p in P.pieces])
for n in (3001,8001):
    zs,rr,m=P.grid(n,nb=80); viol,U=bl.onpath_ic(g,zs,rr,m)
    print('n',len(zs),'IC viol',viol,'gaps',P.gaps())
    cFI=g.cFI
    bnd=[za,zb,zc,zd]
    targets=[cFI*z for z in bnd]+[cFI*lo,cFI*hi]
    # dense uniform scan of each gap
    dense=[]
    for a_,b_ in P.gaps(): dense+=list(np.linspace(a_,b_,402)[1:-1])
    nf1=0; nfi=0; worst=None
    for x in targets+dense:
        # skip on-path rates
        if np.min(np.abs(rr-x))<1e-12: continue
        o1=itlib.iterate(g.B,g.C,g.a,x,zs,U,P.lo,P.hi,crit='D1',maxround=1)
        if o1['minE']>1e-9:
            nf1+=1; worst=x if worst is None else worst
    print('targets',[round(t,4) for t in targets])
    print('one-round D1 failures among %d rates: %d, first failing rate %s'%(len(targets)+len(dense),nf1,worst))
