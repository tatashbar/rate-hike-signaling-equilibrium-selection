"""Read a solution of onesided.py and report its properties.
For each prior p (all grid priors), in an UNCONSTRAINED period:
  (S1) 0 < Dl = H' - G' < 1 and (S2) G' >= 0 on interior types (Assumption NL / Corollary D);
  backfire mass: share of types with r' <= H' (Theorem N(a));
  local stage coefficients at the type m = 0 (the prior mean): C(p) = G'(0), B(p) = H'(0), D(p) = B - C;
  responses per unit of the policy shock nu (on path m = z), averaged over types with the type density:
    dr = r', dpi_t = kappa (H' - r'), dx_t = G' - r', dE x_t = H' - r' - (beta/kappa) Pt',
    dE pi_{t+h} = d/dm E[(A^{h-1} Pi)(rho theta) | m], dE x_{t+h} likewise (A F(p) = E F(rho(p+e))).
Also: slopes of Pi and X over the reachable priors, levels at p = 0, the stationary law of the prior, and in
floor-regime periods the share of types at the floor and the liftoff jump J (pi/kappa units).
Run: python3 -I analyze.py out/sol_*.json  (writes out/ana_*.json and prints a summary)"""
import sys, os, json, numpy as np
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import onesided as O


def stationary(m):
    NP = m.NP; T = np.zeros((NP, NP)); ps = m.ps
    for i, p in enumerate(ps):
        th = np.clip(m.rho * (p + m.es), ps[0], ps[-1]); k = np.clip(np.searchsorted(ps, th) - 1, 0, NP - 2); w = (th - ps[k]) / (ps[k + 1] - ps[k])
        np.add.at(T[i], k, m.we * (1 - w)); np.add.at(T[i], k + 1, m.we * w)
    pi = np.ones(NP) / NP
    for _ in range(5000):
        pi = pi @ T
    return pi


def analyze(fn, priors=None):
    J = json.load(open(fn)); P = J['params']
    m = O.Model(P['n1'], P['n2'], P['rho'], P['kappa'], P['sigma'], P['a'], tuple(P['grid']))
    ps = m.ps; Pi = np.array(J['Pi']); X = np.array(J['X'])
    Afun = lambda F: np.array([m.we @ np.interp(m.rho * (p + m.es), ps, F) for p in ps])
    Fh_Pi = [Pi]; Fh_X = [X]
    for h in range(2, 5):
        Fh_Pi.append(Afun(Fh_Pi[-1])); Fh_X.append(Afun(Fh_X[-1]))
    inner = slice(3, m.NZ - 3); fzi = m.fz[inner] / m.fz[inner].sum()
    statp = stationary(m)
    rows = []
    idx = range(m.NP) if priors is None else [int(np.argmin(np.abs(ps - x))) for x in priors]
    for i in idx:
        p = ps[i]; st = m.stage(p, Pi, X)
        r, H, G, Pt = st['r'], st['H'], st['G'], st['Pt']
        rp = np.gradient(r, m.zs); Hp, Gp = st['Hp'], st['Gp']; Ptp = np.gradient(Pt, m.zs)
        th = m.rho * (p + m.es)
        dEpi = []; dEx = []
        for h in range(4):
            fP = m.W @ np.interp(th, ps, Fh_Pi[h]); fX = m.W @ np.interp(th, ps, Fh_X[h])
            dEpi.append(float(fzi @ np.gradient(fP, m.zs)[inner])); dEx.append(float(fzi @ np.gradient(fX, m.zs)[inner]))
        j0 = int(np.argmin(np.abs(m.zs)))
        row = dict(p=float(p), w=float(statp[i]), kind=st['kind'], back=st['back'],
                   Gp_min=float(Gp[inner].min()), Gp_max=float(Gp[inner].max()), Dl_min=float(st['Dl'][inner].min()), Dl_max=float(st['Dl'][inner].max()),
                   C0=float(Gp[j0]), B0=float(Hp[j0]), D0=float(Hp[j0] - Gp[j0]),
                   dr=float(fzi @ rp[inner]), dpi=float(m.kap * fzi @ (Hp - rp)[inner]), dx=float(fzi @ (Gp - rp)[inner]),
                   dEx0=float(fzi @ (Hp - rp - (O.beta / m.kap) * Ptp)[inner]),
                   dpi_max=float(m.kap * (Hp - rp)[inner].max()),
                   dEpi=dEpi, dEx=dEx)
        fr = J['per_prior'][i]
        row.update(floor_share=fr.get('share'), J=fr.get('J'), poolA=fr.get('poolA'))
        rows.append(row)
    dPi = np.gradient(Pi, ps); dX = np.gradient(X, ps)
    reach = slice(2, m.NP - 2)
    summ = dict(params=P, err=J['err'], iters=J['iters'], linear_zero=J['linear_zero'],
                Pi0=float(np.interp(0, ps, Pi)), X0=float(np.interp(0, ps, X)),
                Pi_mean_stat=float(statp @ Pi), X_mean_stat=float(statp @ X),
                dPi_min=float(dPi[reach].min()), dPi_max=float(dPi[reach].max()), dX_min=float(dX[reach].min()), dX_max=float(dX[reach].max()),
                dPi_at=dict((str(x), float(np.interp(x, ps, dPi))) for x in (-0.75 * m.Pbar, -0.5 * m.Pbar, 0.0, 0.5 * m.Pbar, 0.75 * m.Pbar)),
                psistar=m.kap * (1 - m.s) / (m.s * O.beta * m.rho),
                worst=dict(Gp_min=min(r['Gp_min'] for r in rows), Dl_min=min(r['Dl_min'] for r in rows), Dl_max=max(r['Dl_max'] for r in rows),
                           back_max=max(r['back'] for r in rows), dpi_max=max(r['dpi_max'] for r in rows),
                           dEpi1_min=min(r['dEpi'][0] for r in rows), dEx1_min=min(r['dEx'][0] for r in rows),
                           dEpi_min_all_h=min(min(r['dEpi']) for r in rows), dEx_min_all_h=min(min(r['dEx']) for r in rows),
                           dEx0_max=max(r['dEx0'] for r in rows)),
                C0_range=(min(r['C0'] for r in rows), max(r['C0'] for r in rows)),
                D0_range=(min(r['D0'] for r in rows), max(r['D0'] for r in rows)),
                kinds={k: sum(r['kind'] == k for r in rows) for k in set(r['kind'] for r in rows)})
    # stationary-weighted averages of the responses
    wsum = sum(r['w'] for r in rows)
    avg = lambda key, h=None: sum(r['w'] * (r[key] if h is None else r[key][h]) for r in rows) / wsum
    summ['avg'] = dict(dr=avg('dr'), dpi=avg('dpi'), dx=avg('dx'), dEx0=avg('dEx0'), dEpi1=avg('dEpi', 0), dEpi4=avg('dEpi', 3),
                       dEx1=avg('dEx', 0), dEx4=avg('dEx', 3), C0=avg('C0'), D0=avg('D0'))
    fl = [r for r in rows if r['floor_share'] is not None and r['floor_share'] == r['floor_share'] and 0 < r['floor_share'] < 1]
    if fl:
        summ['floor'] = dict(n_priors_partial=len(fl), J_min=min(r['J'] for r in fl if r['J'] == r['J']), J_max=max(r['J'] for r in fl if r['J'] == r['J']),
                             share_J_pos=sum(r['w'] for r in fl if r['J'] > 0) / max(1e-300, sum(r['w'] for r in fl)),
                             stat_prob_partial=sum(r['w'] for r in fl), poolA_found=sum(bool(r['poolA']) for r in fl),
                             bind_prob_stat=sum(r['w'] * r['floor_share'] for r in rows if r['floor_share'] == r['floor_share']))
    out = dict(summary=summ, rows=rows, ps=ps.tolist(), Pi=Pi.tolist(), X=X.tolist(), dPi=dPi.tolist(), dX=dX.tolist())
    on = os.path.join(os.path.dirname(fn), 'ana_' + os.path.basename(fn)[4:])
    json.dump(out, open(on, 'w'))
    return out


if __name__ == '__main__':
    for fn in sys.argv[1:]:
        o = analyze(fn); S = o['summary']
        print('=====', os.path.basename(fn), 'err %.1e it %d' % (S['err'], S['iters']))
        print(json.dumps({k: v for k, v in S.items() if k not in ('params',)}, indent=1, default=float))
        print('selected priors (p, w, C0, D0, dpi, dEpi1, dEx1, floor_share, J):')
        for r in o['rows'][::20]:
            print('  %+.2f %.4f  C=%.4f D=%.4f  dpi=%+.4f dEpi1=%+.5f dEx1=%+.5f  share=%s J=%s' % (
                r['p'], r['w'], r['C0'], r['D0'], r['dpi'], r['dEpi'][0], r['dEx'][0], r['floor_share'], r['J']))
