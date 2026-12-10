import sys, json, numpy as np, warnings; warnings.filterwarnings('ignore')
import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); sys.path[:0] = [_HERE, _os.path.join(_HERE, '..')]
from mp_lib import Profile
from near_top import check
d=json.load(open(_os.path.join(_HERE, 'adv3_1000.json'))); ps=d['passes']
rng=np.random.default_rng(int(sys.argv[1])); idx=rng.choice(len(ps), int(sys.argv[2]), replace=False)
n=ok=0
for i in idx:
    s=ps[i]['s']; P=Profile(s['D'],s['C'],s['a'],[tuple(p) for p in s['pieces']],s['lo'])
    try: r=check(P, nz=4001, eps=(1e-3,1e-2,5e-2))
    except Exception as e: print('ERR',i,e); continue
    n+=1; good=all(o['I2'] and o['iter_fail'] for o in r); ok+=good
    print(i, 'D=%.3f C/D=%.3f a=%.2f lo=%.3f npieces=%d'%(s['D'],s['C']/s['D'],s['a'],s['lo'],len(s['pieces'])), r[0]['kind'], 'P_R=%.3g'%r[0]['P_R'], 'OK' if good else ('MISS '+str(r)))
print(ok,'/',n)
