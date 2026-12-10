"""Numbers for calibration_final.tex. Run: python3 -I calib_final.py > calib_final_output.txt
Uses r9/calib/calib.py branch() (conventional linear branch, closed forms of the paper).
Units: model period = quarter; per unit of the policy shock nu in an unconstrained period;
sigma=1 so the scaled rate (and sigma*i) rises by c; pi in quarterly rate units, x a level.
"""
import sys, os
_C = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _C)
import calib
from calib import branch, status, elb_stats
from closed_forms import qM, qstar, beta, kappa, sigma
from mpmath import mpf, mp
mp.dps = 30
e = elb_stats(os.path.join(_C, 'fedfunds_monthly_1990_2023.csv'))
qent = mpf(e['entries'])/e['n_unc']; qbar = mpf(e['quarters_elb'])/e['quarters']
print('ELB: months %d/%d, quarters %d/%d=%.4f, entries %d/%d=%.4f, stays %d/%d=%.4f, spells %s' % (
    e['months_elb'], e['months'], e['quarters_elb'], e['quarters'], qbar, e['entries'], e['n_unc'], qent,
    e['stays'], e['n_con'], e['stays']/e['n_con'], e['spells']))
rho = mpf('0.8')
S = [('0.07', mpf('0.07')), ('0.20', mpf('0.2')), ('1/3', mpf(1)/3)]
for a in (mpf(1), mpf(5)):
    print('\n==== rho=0.8, a=%s ====' % a)
    for sl, s in S:
        DM, qm = qM(s, rho, a)
        print('s=%s: q*=%.4f D_M=%.4f q_M=%s' % (sl, float(qstar(s, rho)), float(DM), mp.nstr(qm, 4)))
        for q in (0, qent, mpf('0.10'), qbar):
            r = branch(s, rho, a, q); st = status(s, rho, a, q, r)
            if r is None:
                print('  q=%.4f: %s' % (q, st)); continue
            D, c, psi, chi, C = r['D'], r['c'], r['psi'], r['chi'], r['C']
            u = c - C
            dEx = lambda h: (s - u) if h == 0 else s*rho**h*chi
            dEpi = lambda h: s*rho**h*psi
            # checks of Prop F
            assert abs(r['dpi'] - kappa*(D-u)) < 1e-20 and abs(r['dEx0'] - (s-u)) < 1e-20 and abs(r['dx'] + u) < 1e-20
            phiNS = s/(c - sigma*rho*s*psi)   # NS information share on the real rate (CAL-6)
            gr1 = dEx(1) - dEx(0)             # = u - s + s rho chi
            avg_incl = dEx(2)/3               # avg growth over t..t+2 (x_{t-1} known): level at t+2 /3
            avg_excl = (dEx(3) - dEx(0))/3    # avg growth over t+1..t+3
            print('  q=%.4f [%s] D=%.4f u=%.4f c=%.4f ratio=1-B/c=%.4f | dpi_t=%+.5f dx_t=%+.4f dEx_t=%+.4f | '
                  'dEpi_t+1=%+.6f dEpi_t+4=%+.6f dEx_t+1=%+.6f dEx_t+2=%+.6f dEx_t+4=%+.6f | gr(t->t+1)=%+.4f '
                  'check=%+.4f | avg_t..t+2=%+.6f avg_t+1..t+3=%+.4f | phiNS=%.4f s/c=%.4f | psi=%.5f chi=%.5f' % (
                q, st[:12], D, u, c, r['rel'], r['dpi'], -u, dEx(0), dEpi(1), dEpi(4), dEx(1), dEx(2), dEx(4),
                gr1, u - s + s*rho*chi, avg_incl, avg_excl, phiNS, s/c, psi, chi))
print('\nkappa/(1-beta rho) =', mp.nstr(kappa/(1-beta*rho), 5))

# ---- table rows for calibration_final.tex (rho=0.8, a=1) and Romer-Romer analogue
print('\nTABLE rho=0.8 a=1: s | q | c | ratio | dEx_t | dEpi_t+1 | dEx_t+1 | dE(x_t+1-x_t) | RR=mean_h1..4 dEpi/c | phiNS(real) | status')
for sl, s in S:
    for q in (0, qent, mpf('0.10'), qbar):
        r = branch(s, rho, 1, q); st = status(s, rho, 1, q, r)
        u = r['c'] - r['C']; psi, chi, c = r['psi'], r['chi'], r['c']
        rr = sum(s*rho**h*psi for h in (1, 2, 3, 4))/4/c
        print('%s | %.3f | %.3f | %.3f | %+.3f | %.4f | %.4f | %+.3f | %.5f | %.3f | %s' % (
            sl, q, c, r['rel'], s-u, s*rho*psi, s*rho*chi, u-s+s*rho*chi, rr, s/(c-sigma*rho*s*psi), st))
