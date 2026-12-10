"""Verify Proposition PP numerically: at the certificate rate, the exact D1 test must fail (pool-only profiles, rebuildable from pieces)."""
import sys, json, numpy as np
import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); sys.path[:0] = [_HERE, _os.path.join(_HERE, '..', '..', 'selC', 'iterselect')]
from gsolve import GP, Game; from dlib import onpath_ic, d1_test; from pp_prop import cert
from collections import Counter
c = Counter()
for f in sys.argv[1:]:
    for x in json.load(open(f)):
        if 'pieces' not in x or x.get('status') in ('summary', 'ic'): continue
        if any(p['kind'] != 'pool' for p in x['pieces']): continue
        k = cert(x)
        if not k: continue
        g = Game(x['B'], x['C'], x['a']); P = GP(g, x['lo'], x['hi'], [dict(p) for p in x['pieces']]); zs, r, m = P.grid(4001); v, U = onpath_ic(g, zs, r, m)
        res = d1_test(g, zs, U, k[0]['rate'], P.lo, P.hi); c['checked'] += 1; c['D1 fails at the certificate rate'] += (not res['deterred'])
        c['sole survivor is b'] += (res['surv'] is not None and abs(res['surv'][0] - k[0]['b']) < 2e-3 and abs(res['surv'][1] - k[0]['b']) < 2e-3)
print(dict(c))
