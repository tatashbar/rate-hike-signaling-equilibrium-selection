import sys, json, numpy as np, warnings; warnings.filterwarnings('ignore'); import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); sys.path[:0] = [_HERE, _os.path.join(_HERE, '..')]
from multiprocessing import Pool
from mp_lib import Profile
from near_top import check
d=json.load(open(_os.path.join(_HERE, 'adv3_1000.json'))); ps=d['passes']
def one(i):
    s=ps[i]['s']; P=Profile(s['D'],s['C'],s['a'],[tuple(p) for p in s['pieces']],s['lo'])
    try: return check(P, nz=4001)
    except Exception as e: return str(e)
with Pool(4) as p: res=p.map(one, range(len(ps)))
bad=[(i,r) for i,r in enumerate(res) if isinstance(r,str) or not all(o['I2'] and o['iter_fail'] for o in r)]
I2=sum(1 for r in res if not isinstance(r,str) and all(o['I2'] for o in r)); fl=sum(1 for r in res if not isinstance(r,str) and all(o['iter_fail'] for o in r))
print(f'{len(ps)} D1 equilibria: (I2) at all 3 near-top rates in {I2}; iterated D1 fails at all 3 in {fl}; exceptions/mismatches {len(bad)}')
for i,r in bad[:8]: print(' ', i, ps[i]['s'], r)
json.dump(res, open(_os.path.join(_HERE, 'near_top_adv3.json'),'w'))
