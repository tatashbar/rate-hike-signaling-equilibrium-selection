"""Calibration of the signaling-hikes model against published forecast-response evidence.

Run from this folder:  python3 -I calib.py > calib_output.txt

Part 1: ELB frequency from FRED FEDFUNDS (monthly, 1990-2023), saved in data/.
Part 2: model outputs on the conventional linear branch, using the paper's closed forms
        (papers/signaling-hikes-paper/code/closed_forms.py) and the formulas of r9/v10_forecasts.py
        (copied here as v10_forecasts.py). The branch search is the one in v10_forecasts.py,
        extended from (s, D_M) to (s, 1) so that q between q_M and q* can be reported, with a flag.

Units. The model period is a quarter; i, pi are quarterly rates, x is a level (percent gap).
All "per unit nu" numbers are derivatives with respect to the policy shock nu in an unconstrained
period. The scaled rate is r = sigma*i - A*p, so dr/dnu = c and di/dnu = c/sigma.
Annualized: a rate or inflation rate in annualized percentage points is 4x the quarterly one.
"""
import sys, csv, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from closed_forms import u_conv, G0, G1, qM, qstar, rhobar, beta, kappa, sigma
from mpmath import mpf, findroot, mp

# ---------------------------------------------------------------- Part 1: ELB frequency
def elb_stats(path='data/fedfunds_monthly_1990_2023.csv', thr=0.25):
    rows = list(csv.DictReader(open(path)))
    vals = [float(r['FEDFUNDS']) for r in rows]
    dates = [r['date'] for r in rows]
    nm = len(vals); mon_elb = sum(v <= thr for v in vals)
    qv = [sum(vals[3*k:3*k+3])/3 for k in range(nm//3)]
    qd = [dates[3*k][:4] + 'Q%d' % (k % 4 + 1) for k in range(nm//3)]
    qe = [v <= thr for v in qv]
    nq = len(qv); q_elb = sum(qe)
    # transitions between consecutive quarters
    n_unc = sum(1 for k in range(nq-1) if not qe[k]); entries = sum(1 for k in range(nq-1) if not qe[k] and qe[k+1])
    n_con = sum(1 for k in range(nq-1) if qe[k]); stays = sum(1 for k in range(nq-1) if qe[k] and qe[k+1])
    spells = []; k = 0
    while k < nq:
        if qe[k]:
            j = k
            while j+1 < nq and qe[j+1]: j += 1
            spells.append((qd[k], qd[j], j-k+1)); k = j+1
        else: k += 1
    return dict(months=nm, months_elb=mon_elb, quarters=nq, quarters_elb=q_elb, spells=spells,
                n_unc=n_unc, entries=entries, n_con=n_con, stays=stays)

# ---------------------------------------------------------------- Part 2: model
def branch(s, rho, a, q, n=2000):
    """Conventional linear branch: first zero of G(q,.) on (s,1). Returns None if no zero."""
    s, rho, a, q = map(mpf, (s, rho, a, q))
    DM, qm = qM(s, rho, a)
    if q == 0:
        D = s
    else:
        f = lambda D: (1-q)*G0(D, s, rho, a) + q*G1(D, s, rho)
        top = 1 - mpf('1e-9')
        xs = [s + (top-s)*k/n for k in range(1, n+1)]; v = [f(x) for x in xs]
        D = None
        for k in range(n-1):
            if v[k]*v[k+1] <= 0:
                D = findroot(f, (xs[k], xs[k+1]), solver='bisect'); break
        if D is None:
            return None
    psi = kappa*(D/s-1)/(beta*rho); chi = psi*(1-beta*rho)/kappa
    A = 1 + rho*chi + sigma*rho*psi
    B = s*(A + beta*rho*psi/kappa); C = s*(A-1); u = u_conv(D, a); c = u + C
    # public's expected policy rate h>=1 quarters ahead, per unit nu:
    # unconstrained: E[sigma i | p] = A p + (1-u) delta, delta = (D-s) p /(s(1-D)); constrained: 0.
    ki = A + ((1-u)*(D-s)/(s*(1-D)) if D != s else 0)
    dEi = lambda h: (c if h == 0 else (1-q)*ki*rho**h*s)/sigma
    dEpi = lambda h: psi*rho**h*s
    dEx = lambda h: (s*A - c) if h == 0 else chi*rho**h*s
    Y1 = sum(dEi(h) for h in range(4))                 # 1-year yield, annualized pp, per unit nu
    g3 = mpf(4)/3*(dEx(3) - dEx(0))                    # avg annualized growth forecast, quarters t+1..t+3
    pi3 = mpf(4)/3*sum(dEpi(h) for h in (1, 2, 3))     # avg annualized inflation forecast, t+1..t+3
    pi4 = sum(dEpi(h) for h in (1, 2, 3, 4))           # avg annualized inflation forecast, t+1..t+4 (=4*avg/4)
    return dict(D=D, DM=DM, qM=qm, psi=psi, chi=chi, A=A, B=B, C=C, c=c,
                rel=1 - B/c,                            # inflation response per unit rate / (-1)
                dpi=kappa*(B-c), dEx0=s*A-c, dx=C-c, dEpi4=dEpi(4), dEx4=dEx(4),
                Y1=Y1, g3=g3, pi3=pi3, pi4=pi4,
                NS=g3/Y1, BScpi=pi3/Y1, RR=pi4/(4*c/sigma), g0=4*(s*A-c)/Y1)

def status(s, rho, a, q, r):
    if r is None: return 'no root on (s,1): q>=q*'
    if q == 0: return 'canonical (Thm 5, Cor 2)'
    if r['D'] < r['DM']: return 'refined, proved (Thm 7, q<q_M)'
    return 'Gaussian linear branch only (Thm 6, q_M<=q<q*)'

if __name__ == '__main__':
    mp.dps = 30
    e = elb_stats()
    print('=== ELB frequency, FEDFUNDS monthly 1990-01..2023-12, threshold 0.25 ===')
    print('months %d, at ELB %d, share %.4f' % (e['months'], e['months_elb'], e['months_elb']/e['months']))
    print('quarters %d, quarterly-average at ELB %d, share %.4f' % (e['quarters'], e['quarters_elb'], e['quarters_elb']/e['quarters']))
    print('spells:', e['spells'])
    print('entry hazard P(ELB next q | not ELB now) = %d/%d = %.4f' % (e['entries'], e['n_unc'], e['entries']/e['n_unc']))
    print('stay prob P(ELB next q | ELB now) = %d/%d = %.4f' % (e['stays'], e['n_con'], e['stays']/e['n_con']))
    qbar = e['quarters_elb']/e['quarters']; qent = e['entries']/e['n_unc']

    print('\n=== thresholds ===')
    for s in ('0.1', '1/3', '0.5'):
        sv = mpf(1)/3 if s == '1/3' else mpf(s)
        for rho in ('0.5', '0.8', '0.9'):
            for a in ('1', '5/3', '10'):
                av = mpf(5)/3 if a == '5/3' else mpf(a)
                DM, qm = qM(sv, mpf(rho), av)
                print('s=%-4s rho=%s a=%-4s q*=%.4f D_M=%.4f q_M=%s  ratio(q=0)=%.4f  kappa/(1-beta rho)=%.4f' % (
                    s, rho, a, float(qstar(sv, mpf(rho))), float(DM), mp.nstr(qm, 4),
                    float(branch(sv, rho, av, 0)['rel']), float(kappa/(1-beta*mpf(rho)))))

    print('\n=== model outputs per unit nu (quarterly units unless noted) ===')
    hdr = ('s', 'rho', 'a', 'q', 'D', 'c=sigma di', 'ratio', 'dpi_t', 'dEx_t', 'dEpi_t+4', 'dEx_t+4',
           'Y1(ann)', 'g3(ann)', 'pi3(ann)', 'NS=g3/Y1', 'BS=pi3/Y1', 'RR', 'status')
    print(' | '.join(hdr))
    qs = [0, mpf('0.02'), qent, mpf('0.05'), mpf('0.10'), qbar]
    for s in (mpf('0.1'), mpf(1)/3, mpf('0.5')):
        for rho in ('0.5', '0.8', '0.9'):
            for a in (mpf(1), mpf(5)/3, mpf(10)):
                for q in qs:
                    r = branch(s, rho, a, q)
                    st = status(s, rho, a, q, r)
                    if r is None:
                        print('%.3f | %s | %.3f | %.4f | %s' % (s, rho, a, q, st)); continue
                    print('%.3f | %s | %.3f | %.4f | %.4f | %.4f | %.4f | %+.5f | %+.4f | %+.5f | %+.5f | %.4f | %+.4f | %+.5f | %+.4f | %+.4f | %+.4f | %s' % (
                        s, rho, a, q, r['D'], r['c'], r['rel'], r['dpi'], r['dEx0'], r['dEpi4'], r['dEx4'],
                        r['Y1'], r['g3'], r['pi3'], r['NS'], r['BScpi'], r['RR'], st))

# ---------------------------------------------------------------- Part 3: central table in data units
def central(rho='0.8', a=1, out='central_table.txt'):
    e = elb_stats(); qbar = mpf(e['quarters_elb'])/e['quarters']; qent = mpf(e['entries'])/e['n_unc']
    L = []
    L.append('Central calibration rho=%s, a=%s, beta=0.99, kappa=0.1, sigma=1. q_ent=%.4f, q_bar=%.4f' % (rho, a, qent, qbar))
    L.append('Per unit nu (quarterly units): D, c(=sigma di/dnu), dpi_t, dEx_t, dEpi_t+4, dEx_t+4')
    L.append('Per 1pp (annualized) of the impact policy rate: dpi_t(ann)/di(ann) = kappa*sigma*(B/c-1)')
    L.append('Per 1pp of the model 1-year yield Y1 (annualized): dEx_t, dEpi_t+4 (ann), dEx_t+4, g3 (NS analog), pi3 (BS CPI analog); RR analog per 1pp funds rate')
    L.append('s | q | D | c | ratio | dpi_t | dEx_t | dEpi_t+4 | dEx_t+4 | dpi/di | Y1 | dEx_t/Y1 | dEpi4ann/Y1 | dEx4/Y1 | g3/Y1 | pi3/Y1 | RR | Epi/Ex | 3M/Y1=4c/(sigma Y1) | status')
    for s in (mpf('0.1'), mpf(1)/3, mpf('0.5')):
        DM, qm = qM(s, mpf(rho), mpf(a))
        for q in (0, qent, mpf('0.05'), mpf('0.10'), qbar):
            r = branch(s, rho, a, q); st = status(s, rho, a, q, r)
            if r is None:
                L.append('%.3f | %.4f | %s (q*=%.4f, q_M=%s)' % (s, q, st, float(qstar(s, mpf(rho))), mp.nstr(qm, 4))); continue
            ratio = r['dEpi4']/r['dEx4'] if r['dEx4'] != 0 else float('nan')
            L.append('%.3f | %.4f | %.4f | %.4f | %.4f | %+.5f | %+.4f | %+.5f | %+.5f | %+.4f | %.4f | %+.4f | %+.5f | %+.5f | %+.4f | %+.5f | %+.5f | %s | %s | %s' % (
                s, q, r['D'], r['c'], r['rel'], r['dpi'], r['dEx0'], r['dEpi4'], r['dEx4'],
                kappa*sigma*(r['B']/r['c']-1), r['Y1'], r['dEx0']/r['Y1'], 4*r['dEpi4']/r['Y1'], r['dEx4']/r['Y1'],
                r['NS'], r['BScpi'], r['RR'], ('%.4f' % ratio) if r['dEx4'] != 0 else '-', '%.3f' % (4*r['c']/(sigma*r['Y1'])), st))
        L.append('   s=%.3f: q*=%.4f, D_M=%.4f, q_M=%s' % (s, float(qstar(s, mpf(rho))), float(DM), mp.nstr(qm, 4)))
    L.append('kappa/(1-beta rho) = %.4f' % float(kappa/(1-beta*mpf(rho))))
    open(out, 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))

if __name__ == '__main__':
    print('\n=== central table ===')
    central()
