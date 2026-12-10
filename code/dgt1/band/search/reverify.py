import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))  # sibling modules
"""Dense one-round and iterated D1 re-test of every survivor of search_*.json (pool profiles), and of a sample of separating ones."""
import sys, json, numpy as np, bandlib as bl
from multiprocessing import Pool
from verify import rebuild, dense
def job(rec):
    try:
        P = rebuild(rec); res = dense(P, n=2001, kg=40, kout=60, crits=('D1',))
        return dict(seed=rec['seed'], region=rec['region'], name=rec['name'], B=rec['B'], C=rec['C'], a=rec['a'], lo=rec['lo'], kappa=rec['kappa'],
                    pieces=rec['pieces'], jumps=bl.jump_P(P), band=bl.band_check(P), **res)
    except Exception as e: return dict(seed=rec['seed'], err=str(e)[:100])
if __name__ == '__main__':
    files = sys.argv[2:]; recs = []
    for f in files:
        d = json.load(open(f)); sep = 0
        for r in d:
            if r['status'] != 'survives': continue
            if r['name'] in ('double-Riley', 'Riley-top', 'Riley-bottom'):
                sep += 1
                if sep % 10: continue
            recs.append(r)
    print(len(recs), flush=True); out = []
    with Pool(4) as p:
        for i, o in enumerate(p.imap_unordered(job, recs)):
            out.append(o)
            if i % 50 == 0: print(i, flush=True); json.dump(out, open(sys.argv[1], 'w'), default=float)
    json.dump(out, open(sys.argv[1], 'w'), default=float)
    from collections import Counter
    ok = lambda o: 'D1' in o and o['D1']['iter_fail'] == 0
    print('DONE', Counter((o.get('region'), o.get('name'), ok(o)) for o in out))
    bad = [o for o in out if ok(o) and (o['band']['hike_lowers_P'] > 0 or any(j['inband'] and j['dP'] < -1e-9 for j in o['jumps']))]
    print('dense survivors with a hike lowering P in the band:', len(bad))
