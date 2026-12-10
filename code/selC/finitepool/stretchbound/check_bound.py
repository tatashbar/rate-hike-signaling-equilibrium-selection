"""Theorem S (inflation rise along a backfiring separating stretch): check the exact formula and the two-sided bound
(1) on the certified uniform-prior examples (interval arithmetic for the bounds, mpmath quadrature for the exact rise,
compared with the closed-form endpoint values P = z(D - v)); (2) on random (D, a, C, z_b, v_b) by direct ODE solves."""
import sys, numpy as np
from fractions import Fraction as Fr
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'unicert'))
from cert_uniform import profile, zofq
from mpmath import iv, mp, mpf, quad, exp, log
mp.dps = 30
def bounds(D, a, um, up, u0, C, zb, vb, zstar, vstar=1):
    k = a*D/(1+a); sqd = (vb-1)**2-(vstar-1)**2
    lo = k*zb*sqd/(2*(vb-um)*(vb-up)); hi = k*zstar*sqd/(2*(1-um)*(1-up))
    fb = D*(D-vb)/((D+a)-(1+a)*vb); delta_b = D-fb; rprime = fb+C
    hi_delta = zstar*(1+a)*(vb-u0)**2*delta_b**2/(2*a*D*(1-um)*(1-up))
    return lo, hi, hi_delta, delta_b, rprime
print('(1) certified uniform-prior examples (rho=1/2, a=4, D=17/24, y=1/5)')
for h in ('489/10000', '1/20', '51/1000', '512/10000'):
    P = profile('1/5', Fr(h), Fr(h)); D, a, um, up, u0, C = P['D'], P['a'], P['um'], P['up'], P['u0'], P['C']
    zb, vb = P['z2'], P['vb']; zs = zofq(P, 1-up)
    lo, hi, hid, db, rpb = bounds(D, a, um, up, u0, C, zb, vb, zs)
    dP = (D-1)*zs - zb*(D-vb); dr = (1+C)*zs - (vb+C)*zb          # endpoint values (closed form)
    # exact integral by quadrature at the midpoints (float check of the identity)
    m = lambda x: mpf(x.mid)
    Pm = {k: m(P[k]) for k in ('D', 'a', 'um', 'up', 'z2', 'vb', 'al', 'be')}
    zv = lambda v: Pm['z2']*exp(Pm['al']*log((v-Pm['um'])/(Pm['vb']-Pm['um'])) + Pm['be']*log((v-Pm['up'])/(Pm['vb']-Pm['up'])))
    I = Pm['a']*Pm['D']/(1+Pm['a'])*quad(lambda v: zv(v)*(v-1)/((v-Pm['um'])*(v-Pm['up'])), [1, Pm['vb']])
    rb = db/rpb*dr
    f = lambda x: '%.5e' % float(x.mid)
    print(f' s={h}: lower {f(lo)} <= dP {f(dP)} (quadrature {float(I):.5e}) <= upper {f(hi)} [ratio {float(hi.mid)/float(dP.mid):.4f}];'
          f' delta-form {f(hid)}; rate form (delta_b/r\'_b) dr = {f(rb)}; certified lo<=dP<=hi: {bool(lo.b <= dP.a and dP.b <= hi.a)}')
print('(2) random stretches, direct ODE solve (scipy, rtol 1e-12)')
from scipy.integrate import solve_ivp
rng = np.random.default_rng(7); worst = [np.inf, 0, 0]; n = 0; nviol = 0
for _ in range(1500):
    D = rng.uniform(0.02, 0.98); a = np.exp(rng.uniform(np.log(0.05), np.log(30))); C = rng.uniform(0, 1)
    sq = np.sqrt(a*(a+4*D*(1-D))); um = ((2*D+a)-sq)/(2*(1+a)); up = ((2*D+a)+sq)/(2*(1+a)); u0 = (D+a)/(1+a)
    vb = 1 + np.exp(rng.uniform(np.log(1e-5), np.log(0.5))); zb = rng.uniform(0.01, 0.9)
    rhs = lambda z, w: D*(D*z-w)/((D+a)*z-(1+a)*w)
    ev = lambda z, w: w[0] - z
    ev.terminal = True
    sol = solve_ivp(rhs, (zb, 50*zb+10), [vb*zb], events=ev, rtol=1e-12, atol=1e-15)
    if sol.t_events[0].size == 0: continue
    zs = sol.t_events[0][0]; dP = (D-1)*zs - (D-vb)*zb
    k = a*D/(1+a); lo = k*zb*(vb-1)**2/(2*(vb-um)*(vb-up)); hi = k*zs*(vb-1)**2/(2*(1-um)*(1-up))
    n += 1; nviol += not (lo*(1-1e-9) <= dP <= hi*(1+1e-9))
    worst[0] = min(worst[0], dP/lo); worst[1] = max(worst[1], dP/hi); worst[2] = max(worst[2], hi/dP)
print(f' {n} stretches, violations {nviol}; min dP/lower {worst[0]:.4f}, max dP/upper {worst[1]:.4f}, max upper/dP {worst[2]:.3g}')
