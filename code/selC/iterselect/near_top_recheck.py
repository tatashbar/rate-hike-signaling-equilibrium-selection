import sys, json, numpy as np, warnings; warnings.filterwarnings('ignore'); import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); sys.path[:0] = [_HERE, _os.path.join(_HERE, '..')]
from mp_lib import Profile
from near_top import check
ps=json.load(open(_os.path.join(_HERE, 'adv3_1000.json')))['passes']
for i in (1470, 2047, 3002):
    s=ps[i]['s']; P=Profile(s['D'],s['C'],s['a'],[tuple(p) for p in s['pieces']],s['lo'])
    r=check(P, nz=40001, eps=(1e-3, 3e-3, 1e-2, 3e-2, 5e-2))
    print(i, [(o['eps'], o['I2'], o['iter_fail']) for o in r])
