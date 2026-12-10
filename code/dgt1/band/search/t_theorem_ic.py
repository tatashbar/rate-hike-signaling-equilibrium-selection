import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))  # sibling modules
"""The extended theorem is about every on-path-IC profile (no refinement): single pool with Riley tails (continued through 0
where they cross it) or no tail on a side; Riley-top/bottom; double-Riley. Check r and P nondecreasing on the band, and that
every jump facing 0 raises P, on all IC profiles built (any D1 status)."""
import json, numpy as np, bandlib as bl, gen
from multiprocessing import Pool
from search import draw
def job(seed):
    rng = np.random.default_rng(seed); region = ['fullpool', 'cpool', 'real', 'any'][seed % 4]
    B, C, a, lo, hi = draw(rng, region); g = bl.G(B, C, a); GH = bl.gamma(g, hi); GL = bl.gamma(g, lo); out = []
    cands = []
    if g.real: cands.append(gen.double_riley(g, lo, hi))
    for w in ('top', 'bottom'):
        P = gen.riley_one(g, lo, hi, w)
        if P: cands.append(P)
    for _ in range(8):
        kup, kdn = rng.choice(['riley', 'none']), rng.choice(['riley', 'none'])
        mp = lo + (hi - lo)*rng.uniform(0.02, 0.98); rp = g.cFI*mp + rng.normal(0, 0.3)*max(abs(mp), 0.2)
        cands += gen.single_pool(g, lo, hi, float(rp), float(mp), kup, kdn, GH=GH, GL=GL)
    for P in cands:
        jp = bl.jump_P(P)
        if any(j['dr'] < -1e-12 for j in jp): continue
        zs, r, m = P.grid(1201, nb=20); viol, U = bl.onpath_ic(g, zs, r, m)
        if viol > 1e-7: continue
        bc = bl.band_check(P, n=3001)
        f0 = [j for j in jp if (j['z'] > 1e-12 and any(p[0] == 'pool' and abs(p[1] - j['z']) < 1e-12 for p in P.pieces)) or
              (j['z'] < -1e-12 and any(p[0] == 'pool' and abs(p[2] - j['z']) < 1e-12 for p in P.pieces))]
        out.append(dict(seed=seed, region=region, name=P.name, real=bool(g.real), band=bc, jumps=jp, facing0=f0))
    return out
if __name__ == '__main__':
    res = []
    with Pool(2) as p:
        for o in p.imap_unordered(job, range(70000, 71500)): res += o
    from collections import Counter
    print('IC profiles:', len(res), Counter(r['name'] for r in res))
    bad = [r for r in res if r['band']['hike_lowers_P'] > 0 or r['band']['min_dr'] < -1e-12 or any(j['inband'] and j['dP'] <= 0 for j in r['jumps'] if abs(j['dr']) > 1e-12)]
    print('band violations:', len(bad))
    f0 = [j for r in res for j in r['facing0']]; print('jumps facing 0:', len(f0), 'with dP<=0:', sum(j['dP'] <= 0 for j in f0), 'in band:', sum(j['inband'] for j in f0))
    out_away = [j for r in res for j in r['jumps'] if not j['inband'] and j not in r['facing0'] and abs(j['dr']) > 1e-12]
    print('outside-band jumps facing away:', len(out_away), 'lowering P:', sum(j['dP'] < 0 for j in out_away))
    json.dump(bad[:50], open('t_theorem_ic_bad.json', 'w'), default=float)
