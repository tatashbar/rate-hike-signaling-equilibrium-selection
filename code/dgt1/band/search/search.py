import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))  # sibling modules
"""Random adversarial search over single-pool D>1 profiles with every side type, and separating profiles.
For each IC profile: one-round D1 and iterated D1 at gap and beyond-range rates; for survivors, the band test."""
import sys, json, numpy as np, bandlib as bl, gen
from multiprocessing import Pool
KINDS = ['riley', 'lo', 'hi', 'none']
def draw(rng, region):
    D = 1 + 10**rng.uniform(-1.5, 0.6); C = rng.uniform(0, 1.2)
    if region == 'fullpool':      # a <= D(D-2): needs D>2
        D = 2 + 10**rng.uniform(-1.5, 0.5); a = D*(D - 2)*rng.uniform(0.05, 1.0)
    elif region == 'cpool':       # D(D-2) < a < 4D(D-1)
        lo_, hi_ = max(D*(D - 2), 0.01), 4*D*(D - 1); a = np.exp(rng.uniform(np.log(lo_), np.log(hi_)))
    elif region == 'real':
        a = 4*D*(D - 1)*np.exp(rng.uniform(0, np.log(10)))
    else:
        a = 10**rng.uniform(-2, 1.7)
    lo = -rng.choice([1.0, 0.7, 0.4, 0.15]) if rng.random() < 0.7 else -10**rng.uniform(-1.3, 0)
    return D + C, C, a, lo, 1.0
def job(args):
    seed, region = args; rng = np.random.default_rng(seed)
    B, C, a, lo, hi = draw(rng, region); g = bl.G(B, C, a); recs = []
    try:
        GH = bl.gamma(g, hi); GL = bl.gamma(g, lo)
    except Exception as e: return [dict(seed=seed, status='err', msg=str(e))]
    cands = []
    if rng.random() < 0.25:
        if g.real: cands.append(gen.double_riley(g, lo, hi))
        for w in ('top', 'bottom'):
            P = gen.riley_one(g, lo, hi, w)
            if P: cands.append(P)
    for _ in range(3):
        kup, kdn = rng.choice(KINDS), rng.choice(KINDS)
        if rng.random() < 0.4: kup, kdn = 'riley', 'riley'
        span = hi - lo; mp = lo + span*rng.uniform(0.02, 0.98)
        rp = g.cFI*mp + rng.normal(0, 0.3)*max(abs(mp), 0.2)
        zb = rng.uniform(mp, hi); za = rng.uniform(lo, mp)
        try: cands += gen.single_pool(g, lo, hi, float(rp), float(mp), kup, kdn, zb=zb, za=za, GH=GH, GL=GL)
        except Exception as e: pass
    for P in cands[:6]:
        # r must be nondecreasing across pieces
        jp = bl.jump_P(P)
        if any(j['dr'] < -1e-12 for j in jp): continue
        try:
            ev = bl.evaluate(P, n=1501, k=10, nout=8, full=False)
        except Exception as e:
            recs.append(dict(seed=seed, status='err', msg=str(e)[:100])); continue
        rec = dict(seed=seed, region=region, B=B, C=C, a=a, lo=lo, kappa=g.kappa, real=bool(g.real), name=P.name,
                   pieces=[(p[0], float(p[1]), float(p[2])) + ((float(p[3]), float(p[4])) if p[0] == 'pool' else ()) for p in P.pieces],
                   jumps=jp, **{k: v for k, v in ev.items() if k != 'name'})
        if ev['status'] in ('survives', 'iter-fail'):
            rec['band'] = bl.band_check(P)
        recs.append(rec)
    return recs
if __name__ == '__main__':
    region = sys.argv[1]; n = int(sys.argv[2]); s0 = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    out = []
    with Pool(4) as p:
        for i, rs in enumerate(p.imap_unordered(job, [(s0 + i, region) for i in range(n)])):
            out += rs
            if i % 50 == 0:
                from collections import Counter
                print(i, Counter((r.get('name'), r['status']) for r in out if r['status'] in ('survives', 'iter-fail')), Counter(r['status'] for r in out), flush=True)
                json.dump(out, open(f'search_{region}.json', 'w'), default=float)
    json.dump(out, open(f'search_{region}.json', 'w'), default=float)
    from collections import Counter
    print('DONE', Counter((r.get('name'), r['status']) for r in out))
    bad = [r for r in out if r['status'] == 'survives' and (r['band']['hike_lowers_P'] > 0 or any(j['inband'] and j['dP'] < -1e-9 for j in r['jumps']))]
    print('survivors with a hike lowering P inside the band:', len(bad))
    for r in bad[:10]: print(json.dumps(r, default=float)[:800])
