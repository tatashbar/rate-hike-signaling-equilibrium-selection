"""Targeted scan of the Prop noselCall family (conventional play c z outside one short pool
[y-eps, y+eps] at r_p = u y + C m_p, prior-free pool mean m_p from the indifference formula).
For each eps up to the existence bound Lambda/sqrt(a u) we test IC and D1 numerically and record
whether the jump at z1 raises inflation (the only way this family can backfire)."""
import numpy as np, sys, json, itertools
from d1lib import roots_u
from fp_build import backfire_stats
from fp_check import d1_check, offpath
from d1lib import check_profile

def paper_params():
    s, beta, kappa, sigma = 0.5, 0.99, 0.1, 1.0
    out = []
    for rho in (0.5, 0.7, 0.9):
        DM = 1 - rho * (1 - s)
        for a in (0.5, 1.0, 4.0):
            for D in np.linspace(s, DM, 7)[1:-1]:
                psi = kappa * (D / s - 1) / (beta * rho); chi = psi * (1 - beta * rho) / kappa
                C = s * rho * (chi + sigma * psi)
                out.append((rho, a, D, C))
    return out

def profile(B, C, a, y, eps, lo=-1.0, hi=1.0, n=1601):
    D = B - C; um, u = roots_u(D, a); c = u + C
    Lam = (u - D) * y
    disc = Lam ** 2 - a * u * eps ** 2
    if disc < 0: return None
    mp = y + (Lam - np.sqrt(disc)) / D
    rp = u * y + C * mp
    z1, z2 = y - eps, y + eps
    z = np.unique(np.r_[np.linspace(lo, hi, n), np.linspace(z1, z2, 41)])
    inp = (z >= z1) & (z <= z2)
    r = np.where(inp, rp, c * z); m = np.where(inp, mp, z)
    dP1 = (B * mp - rp) - (B * z1 - c * z1)          # inflation change at the lower jump
    dP2 = (B * z2 - c * z2) - (B * mp - rp)          # at the upper jump
    return z, r, m, dict(u=u, c=c, mp=mp, rp=rp, dP1=dP1, dP2=dP2,
                         thr_bf=2 * (1 - u) * y / (2 - u), eps_exist=Lam / np.sqrt(a * u))

def run(B, C, a, ys, fracs, tag):
    rows = []
    for y, f in itertools.product(ys, fracs):
        D = B - C; um, u = roots_u(D, a)
        eps = f * (u - D) * y / np.sqrt(a * u)
        if y + eps >= 1.0: continue
        pr = profile(B, C, a, y, eps)
        if pr is None: continue
        z, r, m, info = pr
        c = info['c']; z1, z2 = y - eps, y + eps
        out_rates, _ = offpath(r, n_gap=0)
        g = np.r_[np.linspace(c * z1, info['rp'], 62)[1:-1], np.linspace(info['rp'], c * z2, 62)[1:-1]]
        rates = np.r_[out_rates, g]
        cp = check_profile(B, C, a, z, r, m, -1.0, 1.0, rates)
        res = dict(ic=cp['ic'], pbe_fail=len(cp['pbe_fail']), d1_fail=len(cp['d1_fail']), n_rates=len(rates))
        rows.append(dict(tag=tag, B=float(B), C=float(C), a=float(a), y=float(y), frac=float(f), eps=float(eps), ic=float(res['ic']),
                         pbe_fail=res['pbe_fail'], d1_fail=res['d1_fail'], n_rates=res['n_rates'],
                         dP1=float(info['dP1']), dP2=float(info['dP2']), bf_thr_eps=float(info['thr_bf'])))
    return rows

if __name__ == '__main__':
    mode = sys.argv[1]
    ys = [0.05, 0.1, 0.2, 0.35, 0.5, 0.7]
    fracs = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
    allrows = []
    if mode == 'control':
        allrows = run(0.5, 0.3, 1.0, [0.3], [0.1, 0.3, 0.5], 'control')
    elif mode == 'paper':
        for rho, a, D, C in paper_params():
            allrows += run(D + C, C, a, ys, fracs, f'rho={rho} a={a} D={D:.3f}')
    for rw in allrows:
        ok = rw['ic'] < 1e-8 and rw['pbe_fail'] == 0 and rw['d1_fail'] == 0
        rw['d1_pass'] = bool(ok); rw['backfire'] = bool(rw['dP1'] > 1e-12)
    json.dump(allrows, open(f'noselC_{mode}.json', 'w'), indent=0)
    n = len(allrows); p = sum(r['d1_pass'] for r in allrows); bf = sum(r['backfire'] for r in allrows)
    pb = [r for r in allrows if r['d1_pass'] and r['backfire']]
    print(f'{mode}: profiles {n}, D1 pass {p}, backfiring {bf}, D1 pass AND backfiring {len(pb)}')
    for r in allrows[:40] if mode == 'control' else pb[:20]:
        print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})
