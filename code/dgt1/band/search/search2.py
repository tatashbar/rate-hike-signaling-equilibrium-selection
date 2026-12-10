import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))  # sibling modules
import sys, json, numpy as np, bandlib as bl, gen2
from multiprocessing import Pool
from search import draw
def job(args):
    seed, region = args; rng = np.random.default_rng(seed)
    B, C, a, lo, hi = draw(rng, region); g = bl.G(B, C, a); recs = []
    GH = bl.gamma(g, hi); GL = bl.gamma(g, lo); k = g.kappa
    cands = []
    for _ in range(6):
        # pool B with its lower edge inside the band, facing 0
        zc = rng.uniform(0.02, 0.98)*k*hi
        mA = rng.uniform(lo, zc); mB = rng.uniform(zc, hi)
        rA = g.cFI*mA + rng.normal(0, 0.3)*max(abs(mA), 0.1); rB = g.cFI*mB + rng.normal(0, 0.3)*max(abs(mB), 0.1)
        low, up, root = rng.choice(['riley', 'none']), rng.choice(['riley', 'none']), rng.choice(['lo', 'hi'])
        try: cands += gen2.two_pool(g, lo, hi, float(rA), float(mA), float(rB), float(mB), float(zc), root, low, up, GH, GL)
        except Exception as e: pass
    for P in cands[:6]:
        jp = bl.jump_P(P)
        if any(j['dr'] < -1e-12 for j in jp): continue
        ev = bl.evaluate(P, n=1501, k=10, nout=8, full=False)
        rec = dict(seed=seed, region=region, B=B, C=C, a=a, lo=lo, kappa=k, real=bool(g.real), name=P.name,
                   pieces=[(p[0], float(p[1]), float(p[2])) + ((float(p[3]), float(p[4])) if p[0] == 'pool' else ()) for p in P.pieces],
                   jumps=jp, **{kk: v for kk, v in ev.items() if kk != 'name'})
        if ev['status'] in ('survives', 'iter-fail'): rec['band'] = bl.band_check(P)
        recs.append(rec)
    return recs
if __name__ == '__main__':
    region = sys.argv[1]; n = int(sys.argv[2]); s0 = int(sys.argv[3]) if len(sys.argv) > 3 else 10**6
    out = []
    from collections import Counter
    with Pool(int(sys.argv[4]) if len(sys.argv) > 4 else 4) as p:
        for i, rs in enumerate(p.imap_unordered(job, [(s0 + i, region) for i in range(n)])):
            out += rs
            if i % 100 == 0:
                print(i, Counter((r['name'], r['status']) for r in out if r['status'] != 'IC-fail'), Counter(r['status'] for r in out), flush=True)
                json.dump(out, open(f'search2_{region}.json', 'w'), default=float)
    json.dump(out, open(f'search2_{region}.json', 'w'), default=float)
    print('DONE', Counter((r['name'], r['status']) for r in out))
    bad = [r for r in out if r['status'] == 'survives' and (r['band']['hike_lowers_P'] > 0 or any(j['inband'] and j['dP'] < -1e-9 for j in r['jumps']))]
    print('survivors with a hike lowering P inside the band:', len(bad))
    for r in bad[:10]: print(json.dumps(r, default=float)[:900])
