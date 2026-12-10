"""Same three cases; drop grid points within delta of b (other than b itself) to remove near-duplicate types whose
gain intervals differ from b's by less than rounding; also exact-arithmetic check of the round-1 survival of b."""
import sys, json, numpy as np, warnings; warnings.filterwarnings('ignore'); import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); sys.path[:0] = [_HERE, _os.path.join(_HERE, '..')]
from mp_lib import Profile
from iterd1 import iterate, best_deterrence, intervals
ps=json.load(open(_os.path.join(_HERE, 'adv3_1000.json')))['passes']
for i in (1470, 2047, 3002):
    s=ps[i]['s']; P=Profile(s['D'],s['C'],s['a'],[tuple(p) for p in s['pieces']],s['lo'])
    zs,w,m,U=P.grid(40001,200); bd=P.bnd[-1]; b=bd['x']; (wL,mL),(wR,mR)=bd['left'],bd['right']; B,C,a=P.B,P.C,P.a
    for delta in (0, 1e-8, 1e-6):
        keep=(abs(zs-b)>delta)|(zs==zs[np.argmin(abs(zs-b))]); Z,UU=zs[keep],U[keep]
        res=[]
        for e in (1e-3,3e-3,1e-2):
            r=wR+C*b - e*((wR+C*b)-(wL+C*b)); M,H=iterate(B,C,a,r,Z,UU,P.lo,P.hi); g,_=best_deterrence(B,C,a,r,Z,UU,M,nm=300)
            res.append((e, g>1e-13, round(M[0],6), len(H)))
        print(i, 'delta',delta, res)
