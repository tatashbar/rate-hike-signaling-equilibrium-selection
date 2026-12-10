# CHECKS_36, counterexample S ("split pool"): a PBE of G(B,C,a) with C>0, 0<D<1, in which types with the SAME net rate
# play two rates with beliefs m_lo < m_hi and P_hi = -P_lo > 0 (the case w=w', P'=-P of Prop allPBEpred(b)).
# Pure strategies: the pool [z1,z2] is split into a middle interval (rate r_lo) and the two outer pieces (rate r_hi).
# Conventional play c_+ z outside the pool.  Off path: belief r/c in (c lo, c hi), any belief beyond (Lemma BF).
# Consequences checked: (i) a contractionary shock that moves the state from the lower outer piece into the middle
# LOWERS the rate, the belief and hence every later forecast (psi, chi > 0), with output unchanged; (ii) one that moves
# it from the middle to the upper outer piece raises the rate a little and raises inflation by 2|P| (first order,
# no net-rate jump, so no "overshoot").
import numpy as np
from scipy.optimize import brentq, fsolve
from scipy.integrate import quad
from pbelib import Game, check_ic, check_offpath

def coeffs(D, rho=0.5, s=0.5, beta=0.99, kappa=0.1, sigma=1.0):
    psi = kappa*(D/s - 1)/(beta*rho); chi = psi*(1 - beta*rho)/kappa; C = s*rho*(chi + sigma*psi)
    return D + C, C, psi, chi

def run(label, B, C, a, y, frac, psi=None, chi=None, s=0.5, rho=0.5):
    g = Game(B, C, a); D = g.D
    u = ((2*D + a) + np.sqrt(a*(a + 4*D*(1 - D))))/(2*(1 + a)); c = u + C; K = a*(1 - u)
    Lam = (u - D)*y
    elo, ehi = max(2*D*Lam/(D*D + a*u), Lam/D), Lam/np.sqrt(a*u)   # need D eps >= Lam too
    print(f'== {label}: B={B:.5f} C={C:.5f} a={a} D={D:.4f} u+={u:.6f}  D^2={D*D:.4f} vs a u={a*u:.4f}')
    print(f'   eps window [{elo:.6f}, {ehi:.6f}]  (nonempty iff D^2 > a u)')
    if not elo < ehi: print('   empty window'); return
    eps = elo + frac*(ehi - elo); z1, z2 = y - eps, y + eps
    w = u*y; Pabs = np.sqrt(Lam**2 - a*u*eps**2)
    mlo, mhi = (w - Pabs)/D, (w + Pabs)/D
    rlo, rhi = w + C*mlo, w + C*mhi
    print(f'   pool [{z1:.6f},{z2:.6f}], w={w:.6f}, |P|={Pabs:.6f}, m_lo={mlo:.6f}, m_hi={mhi:.6f}  (inside pool: {z1<mlo<mhi<z2})')
    print(f'   r_lo={rlo:.6f} r_hi={rhi:.6f}; gap ends c z1={c*z1:.6f}, c z2={c*z2:.6f}')
    # prior on the pool: density prop. to exp(kap (z-y)); split: middle [c1,c2] -> r_lo, outer -> r_hi
    def mean(lo_, hi_, kap):
        f = lambda z: np.exp(kap*(z - z2))
        return quad(lambda z: z*f(z), lo_, hi_)[0], quad(f, lo_, hi_)[0]
    def eqs(x, kap):
        c1, c2 = x
        n_m, d_m = mean(c1, c2, kap)
        n1, d1 = mean(z1, c1, kap); n2, d2 = mean(c2, z2, kap)
        return [n_m/d_m - mlo, (n1 + n2)/(d1 + d2) - mhi]
    sol = None
    for kap in np.linspace(0, 400, 801):
        n, d = mean(z1, z2, kap); M = n/d
        if not (mlo < M < mhi): continue
        for g0 in [(mlo - 0.3*eps, mlo + 0.3*eps), (z1 + 0.2*eps, mlo + 0.1*eps), (mlo - 0.6*eps, mlo + 0.6*eps)]:
            x, info, ier, msg = fsolve(eqs, g0, args=(kap,), full_output=True, xtol=1e-14)
            if ier == 1 and z1 < x[0] < x[1] < z2 and max(abs(np.array(eqs(x, kap)))) < 1e-12:
                sol = (kap, x); break
        if sol: break
    if sol is None: print('   no split found'); return
    kap, (c1, c2) = sol
    print(f'   prior tilt kappa={kap:.2f}; split: r_hi on [{z1:.6f},{c1:.6f}) U ({c2:.6f},{z2:.6f}], r_lo on [{c1:.6f},{c2:.6f}]'
          f'  Bayes residuals {np.array(eqs((c1, c2), kap))}')
    lo, hi = -1.0, 1.0
    pieces = [('ray', lo, z1, c), ('ray', z2, hi, c), ('offer', rlo, mlo), ('offer', rhi, mhi)]
    U = lambda z: np.where((z >= z1) & (z <= z2), Pabs**2 + a*(z - w)**2, K*z*z)
    zg = np.unique(np.concatenate([np.linspace(lo, hi, 40001), np.linspace(z1 - 1e-3, z2 + 1e-3, 20001)]))
    print(f'   on-path IC: max(U - min over offers) = {check_ic(g, pieces, U, zg):.2e}')
    gap = np.concatenate([np.linspace(c*z1, c*z2, 3001)[1:-1]])
    gap = gap[(np.abs(gap - rlo) > 1e-12) & (np.abs(gap - rhi) > 1e-12)]
    v1, r1 = check_offpath(g, U, zg, gap, lambda r: r/c)
    out = np.concatenate([np.linspace(-4, c*lo, 400, endpoint=False), np.linspace(c*hi, 4, 400)[1:]])
    # beyond the range every belief must deter (Lemma BF); test the WORST belief: exact minimizer over m in I
    def worstL(r, z):
        ms = np.clip((B*r + a*C*(r - z))/(B*B + a*C*C), lo, hi)
        return g.L(r, ms, z)
    worst = min(np.min(worstL(r, zg) - U(zg)) for r in out)
    print(f'   off path: gap rates, belief r/c: min(L-U) = {v1:.3e};  beyond range, worst belief: min(L-U) = {worst:.3e}')
    # economics
    print(f'   lower outer piece -> middle (z up): dr = {rlo - rhi:+.6f}, dm = {mlo - mhi:+.6f}, dP = {-2*Pabs:+.6f}, d output = 0')
    print(f'   middle -> upper outer piece (z up): dr = {rhi - rlo:+.6f}, dP = {2*Pabs:+.6f}  (dP/dr = {2*Pabs/(rhi - rlo):.2f}), net-rate jump j = 0')
    if psi is not None:
        print(f'   forecast revisions lower piece -> middle: dE pi_(t+1) = {psi*rho*s*(mlo - mhi):+.3e}, dE x_(t+1) = {chi*rho*s*(mlo - mhi):+.3e}'
              f'  (psi={psi:.4f}, chi={chi:.4f})')

B, C, psi, chi = coeffs(0.73)
run('rho=1/2, a=1/2, stage coefficients at D=0.73 (formula of eq:coeffs)', B, C, 0.5, 0.6, 0.5, psi, chi)
run('generic: D=0.9, C=0.1, a=0.05', 1.0, 0.1, 0.05, 0.5, 0.5)
B, C, psi, chi = coeffs(17/24)
run('paper point rho=1/2, a=4, D=17/24 (expected empty: D^2 < a u)', B, C, 4.0, 0.2, 0.5, psi, chi)
