"""General adversarial search for D1 / iterated-D1 survivors at D > 1 (selection-C, classify/).

A profile is a bottom piece, K pools, and a top piece:
  bottom: 'riley' (gamma_lo from lo, continued past z = 0 when the curve goes there) or 'pool' (pool 1 starts at lo)
  top:    'riley' (gamma_hi from hi) or 'pool' (pool K ends at hi)
  K = 1..4 pools; optionally one off-Riley separating stretch ('nrt') between two pools, started at a pool's top edge.
Pool beliefs m_i are drawn freely inside the pool's type interval. Any such set of means is the mean of some prior
density on [lo, hi] (each interval's density can be tilted independently), so this covers every prior ("tilted priors").
Boundaries between pools solve the boundary type's indifference (linear in z); bottom and top boundaries solve it on the
Riley curves. Stage 1: IC, coarse D1, coarse iterated D1 (dlib.evaluate). Survivors go to gdense.py.
Run: python3 gsolve.py NJOBS SEED0 OUT.json [seconds per job]"""
import sys, json, time, numpy as np
import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); sys.path[:0] = [_HERE, _os.path.join(_HERE, '..', '..', 'selC', 'iterselect')]
from multiprocessing import Pool
from scipy.optimize import brentq
from dlib import *; from dgt1 import riley_half
from kappa import kappa
import dlib as _dl
_orig_rates = _dl.rates
def _rates(lo_r, hi_r, gaps, k=20, nout=30):
    if hi_r - lo_r < 1e-9: hi_r = lo_r + 1e-3
    return _orig_rates(lo_r, hi_r, gaps, k, nout)
_dl.rates = _rates

def curve(g, zend, n=6000):
    """Riley curve through (cFI zend, zend), followed toward the interior until m turns. Returns (sol, s_end, r, m, s) with m increasing."""
    sol = riley_half(g, zend); s = np.unique(np.r_[np.linspace(0, sol.t[-1], n), np.geomspace(1e-12, sol.t[-1], n)]); r, m = sol.sol(s)
    k = int(np.argmax(m)) if zend < 0 else int(np.argmin(m))
    r, m, s = r[:k+1], m[:k+1], s[:k+1]
    o = np.argsort(m) if zend < 0 else np.argsort(-m); r, m, s = r[o], m[o], s[o]
    keep = np.r_[True, np.abs(np.diff(m)) > 1e-15]; r, m, s = r[keep], m[keep], s[keep]
    if zend > 0: r, m, s = r[::-1], m[::-1], s[::-1]
    return sol, r, m, s

def cross(g, cv, rp, mp, side, rng):
    """Type z on Riley curve cv indifferent between its own point and the pool (rp, mp). side='below': curve below the pool
    (z < mp, r(z) < rp); side='above': z > mp, r(z) > rp. Returns (z, r) or None (random choice among roots)."""
    sol, r, m, s = cv
    f = g.L(r, m, m) - g.L(rp, mp, m)
    ok = (m < mp) & (r < rp) if side == 'below' else (m > mp) & (r > rp)
    idx = [i for i in range(len(m) - 1) if ok[i] and ok[i+1] and f[i]*f[i+1] < 0]
    if not idx: return None
    i = idx[rng.integers(len(idx))]
    F = lambda t: (lambda x: g.L(x[0], x[1], x[1]) - g.L(rp, mp, x[1]))(sol.sol(t))
    try: t = brentq(F, min(s[i], s[i+1]), max(s[i], s[i+1]), xtol=1e-15)
    except Exception: return None
    rr, mm = sol.sol(t); return float(mm), float(rr)

def boundary(g, A, Bp):
    """Type indifferent between pools A=(r,m) and B=(r,m): linear in z."""
    f = lambda z: g.L(A[0], A[1], z) - g.L(Bp[0], Bp[1], z); f0, f1 = f(0.0), f(1.0)
    return None if abs(f1 - f0) < 1e-14 else -f0/(f1 - f0)

class GP:
    def __init__(self, g, lo, hi, pieces):
        self.g, self.lo, self.hi, self.pieces = g, lo, hi, pieces
    def grid(self, n=1501, nb=80):
        cuts = [p['z0'] for p in self.pieces[1:]]
        extra = [c + sg*np.geomspace(1e-10, 1e-2, nb) for c in cuts for sg in (-1, 1)]
        zs = np.unique(np.r_[np.linspace(self.lo, self.hi, n), np.concatenate(extra) if extra else [], cuts])
        zs = zs[(zs >= self.lo) & (zs <= self.hi)]; r = np.zeros_like(zs); m = np.zeros_like(zs)
        for j, p in enumerate(self.pieces):
            last = j == len(self.pieces) - 1
            sel = (zs >= p['z0']) & ((zs <= p['z1']) if last else (zs < p['z1']))
            if p['kind'] == 'pool': r[sel] = p['r']; m[sel] = p['m']
            else: r[sel] = np.interp(zs[sel], p['zz'], p['rr']); m[sel] = zs[sel]
        return zs, r, m
    def ends(self, p):
        if p['kind'] == 'pool': return (p['r'], p['m']), (p['r'], p['m'])
        return (float(np.interp(p['z0'], p['zz'], p['rr'])), p['z0']), (float(np.interp(p['z1'], p['zz'], p['rr'])), p['z1'])
    def gaps(self):
        out = []
        if len(self.pieces) == 1: return [(self.pieces[0]['r'] - 0.5, self.pieces[0]['r']), (self.pieces[0]['r'], self.pieces[0]['r'] + 0.5)]
        for p, q in zip(self.pieces[:-1], self.pieces[1:]):
            a_ = self.ends(p)[1][0]; b_ = self.ends(q)[0][0]
            if b_ - a_ > 1e-9: out.append((a_, b_))
        return out
    def jumps(self, k):
        """Each boundary with a rate jump: (z, inflation rises?, inside band?, edge shape)."""
        B, C = self.g.B, self.g.C; s = 1 + C; cF = self.g.cFI; out = []
        for p, q in zip(self.pieces[:-1], self.pieces[1:]):
            (r0, m0) = self.ends(p)[1]; (r1, m1) = self.ends(q)[0]; z = q['z0']
            if r1 - r0 <= 1e-9: continue
            up = (B*m1 - r1) > (B*m0 - r0)
            if p['kind'] == 'pool' and q['kind'] == 'pool': shape = 'pool-pool'
            else:
                sep_above = q['kind'] != 'pool'; rho = (r1 if sep_above else r0)/z if z != 0 else np.inf
                zpos = z > 0
                # outer edges (mirror for z < 0): z>0: sep above with rho<1+C, or sep below with rho>cFI
                if zpos: outer = (sep_above and rho < s) or ((not sep_above) and rho > cF)
                else: outer = ((not sep_above) and rho < s) or (sep_above and rho > cF)
                shape = 'outer' if outer else 'non-outer'
            out.append(dict(z=float(z), up=bool(up), band=bool(k*self.lo < z < k*self.hi), shape=shape))
        return out

MODE = 'any'
def draw(g, lo, hi, rng, cv_lo, cv_hi):
    K = int(rng.integers(1, 5)); bot = rng.choice(['riley', 'pool']); top = rng.choice(['riley', 'pool'])
    if MODE == 'riley':
        K = int(rng.integers(2, 5)); bot, top = [('riley', 'riley'), ('riley', 'pool'), ('pool', 'riley')][rng.integers(3)]
    nrt = K >= 2 and rng.random() < 0.25
    if K == 1 and bot == 'pool' and top == 'pool' and rng.random() < 0.95: return None, 'skip complete pooling'
    span = g.cFI*max(abs(lo), hi)
    ms = np.sort(rng.uniform(lo, hi, K)); rs = np.sort(rng.uniform(-1.3*span, 1.3*span, K))
    pools = list(zip(rs, ms)); pieces = []
    # bottom
    if bot == 'riley' and MODE == 'riley':
        sol, r, m, s_ = cv_lo; i = int(rng.integers(len(m)//20, len(m) - 1)); z1, r1 = float(m[i]), float(r[i])
        U1 = g.L(r1, z1, z1); w = np.sqrt((1 + g.a)*U1/g.a); mlo, mhi = max(z1, (z1 - w)/g.D), min(hi, (z1 + w)/g.D)
        if mhi <= mlo: return None, 'no bottom'
        m1 = rng.uniform(mlo, mhi)
        A2 = 1 + g.a; A1 = -2*(g.B*m1 + g.a*(z1 + g.C*m1)); A0 = (g.B*m1)**2 + g.a*(z1 + g.C*m1)**2 - U1; dd = A1*A1 - 4*A2*A0
        if dd < 0: return None, 'no bottom'
        cand = [x for x in ((-A1 - np.sqrt(dd))/(2*A2), (-A1 + np.sqrt(dd))/(2*A2)) if x > r1]
        if not cand: return None, 'no bottom'
        rp1 = cand[rng.integers(len(cand))]
        rest = sorted(zip(rng.uniform(rp1, rp1 + 2.6*span, K - 1), rng.uniform(m1, hi, K - 1)))
        ms_r = sorted([x[1] for x in rest]); rs_r = sorted([x[0] for x in rest])
        pools = [(rp1, m1)] + list(zip(rs_r, ms_r))
    if bot == 'riley':
        if MODE != 'riley':
            c = cross(g, cv_lo, *pools[0], 'below', rng)
            if c is None: return None, 'no bottom'
            z1, r1 = c
        sol, r, m, s_ = cv_lo; sel = m <= z1
        pieces.append(dict(kind='sep', z0=lo, z1=z1, zz=np.r_[m[sel], z1], rr=np.r_[r[sel], r1], tag='riley_lo'))
        zprev = z1
    else: zprev = lo
    # pools (with an optional off-Riley stretch after pool j)
    jn = int(rng.integers(0, K - 1)) if nrt else -1
    for i, (rp, mp) in enumerate(pools):
        if i > 0 and not (i - 1 == jn):
            zb = boundary(g, pools[i-1], (rp, mp))
            if zb is None or not (pieces[-1]['z0'] < zb and pools[i-1][1] < zb < mp): return None, 'pool order'
            pieces[-1]['z1'] = zb; zprev = zb
        if i > 0 and i - 1 == jn:
            # off-Riley stretch from the top edge of the previous pool, then this pool
            pr, pm = pools[i-1]; zt = pm + rng.uniform(0.02, 0.6)*(mp - pm)
            if zt <= pieces[-1]['z0'] or zt <= 0: return None, 'nrt start'
            rr = start_roots(g, zt, g.L(pr, pm, zt)); rr = [x for x in rr if x > pr]
            if not rr: return None, 'nrt root'
            rb = rr[rng.integers(len(rr))]
            ta = tail_arrays(g, rb, zt)
            if ta is None: return None, 'nrt tail'
            tr, tm = ta; sel = (tm >= zt) & (tm < mp)
            if sel.sum() < 5: return None, 'nrt short'
            tr, tm = tr[sel], tm[sel]; f = g.L(tr, tm, tm) - g.L(rp, mp, tm); okk = tr < rp
            idx = [j for j in range(len(tm) - 1) if okk[j] and okk[j+1] and f[j]*f[j+1] < 0]
            if not idx: return None, 'nrt end'
            j = idx[0]; ze = tm[j] - f[j]*(tm[j+1] - tm[j])/(f[j+1] - f[j])
            if not (zt < ze < mp): return None, 'nrt end order'
            pieces[-1]['z1'] = zt
            pieces.append(dict(kind='sep', z0=zt, z1=ze, zz=tm, rr=tr, tag='nrt')); zprev = ze
        pieces.append(dict(kind='pool', r=float(rp), m=float(mp), z0=zprev, z1=None))
    # top
    if top == 'riley':
        c = cross(g, cv_hi, *pools[-1], 'above', rng)
        if c is None: return None, 'no top'
        zt, rt = c
        if not (pieces[-1]['z0'] < pools[-1][1] < zt): return None, 'top order'
        pieces[-1]['z1'] = zt; sol, r, m, s = cv_hi; sel = m >= zt
        pieces.append(dict(kind='sep', z0=zt, z1=hi, zz=np.r_[zt, m[sel]], rr=np.r_[rt, r[sel]], tag='riley_hi'))
    else:
        pieces[-1]['z1'] = hi
        if not (pieces[-1]['z0'] < pools[-1][1] < hi): return None, 'top order'
    # each pool's belief strictly inside its own type interval (some prior gives it)
    for p in pieces:
        if p['kind'] == 'pool' and not (p['z0'] < p['m'] < p['z1']): return None, 'belief outside pool'
        if p['z1'] <= p['z0']: return None, 'empty piece'
    sig = '%s|%s|K%d%s' % (bot, top, K, '|nrt' if nrt else '')
    return GP(g, lo, hi, pieces), sig

def job(args):
    seed, secs = args; rng = np.random.default_rng(seed); t0 = time.time()
    D = 1 + rng.exponential(0.8); C = rng.uniform(0.02, 1.0); B = C + D; a = float(np.exp(rng.uniform(np.log(.03), np.log(5))))
    lo = -1.0; hi = float(rng.choice([1.0, rng.uniform(0.3, 2.5)]))
    g = Game(B, C, a)
    try: k = kappa(B, C, a)
    except Exception: k = np.nan
    try: cv_lo, cv_hi = curve(g, lo), curve(g, hi)
    except Exception as e: return [dict(seed=seed, status='curve error')]
    out = []; tries = 0; fails = {}
    while time.time() - t0 < secs:
        tries += 1
        try: P, sig = draw(g, lo, hi, rng, cv_lo, cv_hi)
        except Exception as e: P, sig = None, 'error'
        if P is None: fails[sig] = fails.get(sig, 0) + 1; continue
        try: ev = evaluate(P, n=1501, k=10, nout=16, iter_k=6)
        except Exception as e: ev = dict(status='eval error')
        if ev['status'] == 'ic': fails['ic'] = fails.get('ic', 0) + 1; continue
        rec = dict(seed=seed, B=B, C=C, a=a, lo=lo, hi=hi, real=bool(g.real), kappa=float(k), sig=sig,
                   pieces=[{kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv) for kk, vv in p.items() if kk not in ('zz', 'rr')} for p in P.pieces],
                   jumps=P.jumps(k), **{kk: (v if isinstance(v, str) else bool(v) if isinstance(v, (bool, np.bool_)) else float(v)) for kk, v in ev.items()})
        if ev['status'] == 'D1': rec['full'] = [{kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv) for kk, vv in p.items()} for p in P.pieces]
        out.append(rec)
    out.append(dict(seed=seed, status='summary', tries=tries, built=len(out), fails=fails))
    return out

if __name__ == '__main__':
    nj, s0, OUT = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; secs = float(sys.argv[4]) if len(sys.argv) > 4 else 60
    if len(sys.argv) > 5: MODE = sys.argv[5]
    res = []
    with Pool(4) as pool:
        for o in pool.imap_unordered(job, [(s0 + i, secs) for i in range(nj)]):
            res += o; json.dump(res, open(OUT, 'w'))
            from collections import Counter
            c = Counter((x['status'], x.get('iter_survives')) for x in res if x['status'] != 'summary'); print(len(res), dict(c), flush=True)
