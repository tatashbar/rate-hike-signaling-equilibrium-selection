"""Targeted adversarial search for an equilibrium that passes D1 and survives iterated D1 (0<D<1, C>0).
Families (mp_lib Profile, conventional play below): k = 1..4 small pools with tilted means (beta(0.3,0.3)), either root,
adjacent or separated by Low/Up branches, the first pool possibly below 0; asymmetric intervals lo in {-1,-0.3,-0.05,-0.01,-0.002}.
Screen: on-path IC, exact one-round D1 at rates packed near every gap end, beyond the range and at r_FI(hi), r_FI(lo);
then iterated D1 at rates packed near both ends of every gap (tolerance 1e-13).  Survivors are re-checked on a fine grid."""
import sys, json, numpy as np, time
from multiprocessing import Pool
import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); sys.path[:0] = [_HERE, _os.path.join(_HERE, '..')]
from mp_lib import Profile, ic_violation, d1_fails
from iterd1 import iterate, best_deterrence
from near_top import check as near_top
def rates_for(P, r, k, nout):
    span = r.max() - r.min(); g = np.r_[np.geomspace(1e-7, 0.5, k), 1 - np.geomspace(1e-7, 0.5, k)]
    out = [rl + (rr - rl)*g for rl, rr, _ in P.gaps()]
    o = np.geomspace(1e-7, 4*span + 2, nout); out += [r.max() + o, r.min() - o]
    cFI = P.C + (P.D + P.a)/(1 + P.a)
    for end, rr in ((P.hi, r.max()), (P.lo, r.min())):
        rf = cFI*end; out.append(rf + np.linspace(-0.05, 0.05, 11)*abs(rf - rr)); out.append(np.linspace(rr, rr + 1.5*(rf - rr), 4*nout)[1:])
    x = np.concatenate(out)
    off = (x > r.max()) | (x < r.min())
    for rl, rr, _ in P.gaps(): off |= (x > rl) & (x < rr)
    return x[off]
def sample(rng):
    D = rng.uniform(0.3, 0.97); a = float(np.exp(rng.uniform(np.log(0.1), np.log(25)))); C = D*float(np.exp(rng.uniform(np.log(0.002), np.log(8))))
    lo = float(rng.choice([-1.0, -0.3, -0.05, -0.01, -0.002])); k = int(rng.choice([1, 2, 3, 4], p=[0.15, 0.25, 0.35, 0.25]))
    z = rng.uniform(lo*0.5 if rng.random() < 0.3 else 0.0, 0.6)
    fr = lambda: min(max(float(rng.choice([rng.uniform(0.01, 0.99), rng.beta(0.3, 0.3)])), 1e-3), 1 - 1e-3)
    pieces = [('conv', z)]
    for i in range(k):
        if i > 0 and rng.random() < 0.15:
            z += float(np.exp(rng.uniform(np.log(1e-5), np.log(0.1)))); pieces.append(('branch', z, str(rng.choice(['low', 'up'], p=[0.3, 0.7]))))
        wd = float(np.exp(rng.uniform(np.log(1e-4), np.log(0.3)))); mean = z + wd*fr(); z += wd
        pieces.append(('pool', z, mean, str(rng.choice(['hi', 'lo'], p=[0.8, 0.2])) if i > 0 else 'hi'))
    if z >= 0.98: return None
    pieces.append(('branch', 1.0, 'up'))
    return dict(D=D, C=C, a=a, lo=lo, pieces=pieces)
def evaluate(P, nz, k, nout, nb, tol=1e-13):
    zs, w, m, U = P.grid(n=nz, nb=nb)
    if ic_violation(P, zs, U, w, m) > 1e-10: return 'ic'
    r = w + P.C*m
    if d1_fails(P, zs, U, rates_for(P, r, k, nout), both=False): return 'd1'
    res = []
    for (rl, rr, x) in P.gaps():
        g = np.r_[np.geomspace(1e-7, 0.5, k), 1 - np.geomspace(1e-7, 0.5, k)]; f = 0
        for rate in rl + (rr - rl)*g:
            M, H = iterate(P.B, P.C, P.a, rate, zs, U, P.lo, P.hi); gg, _ = best_deterrence(P.B, P.C, P.a, rate, zs, U, M, nm=150); f += gg > tol
        res.append(int(f))
    return dict(iter_fail_per_gap=res, killed=any(f > 0 for f in res))
def run(args):
    seed, n = args; rng = np.random.default_rng(seed); cnt = {}; passes = []; flags = []
    bump = lambda key: cnt.__setitem__(key, cnt.get(key, 0) + 1)
    for _ in range(n):
        s = sample(rng)
        if s is None: continue
        try:
            P = Profile(s['D'], s['C'], s['a'], s['pieces'], s['lo'])
            if not P.ok or not P.bnd: bump('unbuilt'); continue
            r = evaluate(P, 1501, 10, 20, 30)
            if isinstance(r, str): bump(r); continue
            r = evaluate(P, 4001, 20, 40, 80)            # confirm the one-round D1 pass on a finer grid
            if isinstance(r, str): bump('fine-' + r); continue
        except Exception as e: bump('err'); continue
        bump('D1pass'); bump('D1pass_k%d' % sum(p[0] == 'pool' for p in s['pieces']))
        try: nt = near_top(P)
        except Exception: nt = None
        rec = dict(s=s, r=r, near_top=nt); passes.append(rec)
        if nt is not None and not all(o['I2'] and o['iter_fail'] for o in nt): bump('near_top_mismatch')
        if not r['killed']:
            r2 = evaluate(P, 20001, 40, 80, 300); rec['fine'] = r2
            if isinstance(r2, str) or r2['killed']: bump('coarse-only')
            else: bump('SURVIVOR'); flags.append(rec)
    return cnt, passes, flags
if __name__ == '__main__':
    N = int(sys.argv[1]); seed0 = int(sys.argv[2]); t0 = time.time()
    with Pool(4) as p: out = p.map(run, [(seed0 + i, N//16) for i in range(16)])
    cnt = {}
    for c, _, _ in out:
        for k, v in c.items(): cnt[k] = cnt.get(k, 0) + v
    passes = [x for _, ps, _ in out for x in ps]; flags = [x for _, _, fl in out for x in fl]
    print(cnt, 'time %.0fs' % (time.time() - t0))
    json.dump(dict(counts=cnt, passes=passes, flags=flags), open(_os.path.join(_HERE, 'adv3_%d.json' % seed0), 'w'), default=float)
