# Round 16: rigorous defect at dense points in the two switch cells (anchored <-> through-zero), and the switch point p_s.
import sys,json; sys.path.insert(0,'.')
import numpy as np
from fractions import Fraction as Fr
from r13_ia import IA
from r13_disc import Disc
from r13_solve import qof
from r15_between import EncP
rho,f,xf,npt=float(sys.argv[1]),float(sys.argv[2]),sys.argv[3],int(sys.argv[4])
M=Disc(rho=Fr(str(rho)),q=qof(rho,f),Np=32,K=40,Na=81); x=np.load(xf); E=EncP(M,x); n=M.n
pc=np.linspace(-float(M.Pb.mid),float(M.Pb.mid),n)
def kind_or_none(p):
    try: return E.kind(IA.c(np.array(p)))
    except ValueError: return None
ks=[kind_or_none(p) for p in pc]; out=dict(rho=rho,f=f,cells=[])
for c in range(n-1):
    if ks[c]==ks[c+1]: continue
    a,b=pc[c],pc[c+1]
    # p_s: bisection on the kind (float location; rigorous kinds are decided at each sample below)
    lo,hi=a,b
    for _ in range(60):
        m=(lo+hi)/2; k=kind_or_none(m)
        if k==ks[c]: lo=m
        elif k==ks[c+1]: hi=m
        else: break
    ps=[a+(b-a)*i/npt for i in range(npt+1)]
    good=[]; fail=[]
    for p in ps:
        try: o=E.run_at([p])[0]; good.append(o)
        except Exception as e: fail.append((p,str(e)[:40]))
    am=lambda iv: max(abs(iv[0]),abs(iv[1]))
    # nearest certified points to p_s on each side
    left=[o['p'] for o in good if o['p']<lo]; right=[o['p'] for o in good if o['p']>hi]
    cell=dict(cell=c,p_a=a,p_b=b,p_s=[lo,hi],kinds=[ks[c],ks[c+1]],n_cert=len(good),n_fail=len(fail),fails=fail[:6],
              max_dP=max(am(o['dP']) for o in good),max_dX=max(am(o['dX']) for o in good),
              gap_left=lo-max(left) if left else None,gap_right=min(right)-hi if right else None,points=good)
    out['cells'].append(cell); print(json.dumps({k:v for k,v in cell.items() if k!='points'}),flush=True)
json.dump(out,open('r16_switch_%s_%s.json'%(rho,f),'w'),indent=1)
