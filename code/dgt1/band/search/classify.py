import json, sys
from collections import Counter
d = json.load(open(sys.argv[1])); C = Counter(); ex = {}
for o in d:
    if 'D1' not in o or o['D1']['iter_fail'] or o['ic'] > 1e-7: continue
    pl = [p for p in o['pieces'] if p[0] == 'pool']
    if not pl: shape = o['name']
    else:
        _, za, zb, rp, mp = pl[0]; lo = o['lo']
        full = abs(za - lo) < 1e-9 and abs(zb - 1) < 1e-9; endp = abs(za - lo) < 1e-9 or abs(zb - 1) < 1e-9
        has0 = za < 0 < zb
        shape = 'full' if full else (('end' if endp else 'interior') + ('-contains0' if has0 else '-off0'))
        D = o['B'] - o['C']; reg = o['region']
        o['shape'] = shape; o['mid_dev'] = (mp - (za + zb)/2)/(zb - za)
    C[(o['region'], shape)] += 1
    key = (o['region'], shape)
    if key not in ex or abs(o.get('mid_dev', 0)) < abs(ex[key].get('mid_dev', 0)): ex[key] = o
for k, v in sorted(C.items()): print(k, v)
print('--- example per class (closest to the uniform-prior midpoint):')
for k, o in sorted(ex.items()):
    pl = [p for p in o['pieces'] if p[0] == 'pool']
    print(k, 'seed', o['seed'], 'B=%.4f C=%.4f a=%.4f lo=%.4f kappa=%.3f' % (o['B'], o['C'], o['a'], o['lo'], o['kappa']),
          ('pool [%.4f,%.4f] rp=%.4f mp=%.4f middev=%.3f' % (*pl[0][1:], o['mid_dev'])) if pl else '',
          'jumps', [(round(j['z'], 3), round(j['dr'], 3), round(j['dP'], 3), j['inband']) for j in o['jumps']])
