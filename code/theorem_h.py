"""Arithmetic of the conditional argument for the continuous model (open-problems note, Problem 2), rho=1/2, f=0.1, on odd functions.
Lemma Q: K_B <= K_N/(1-K_N eta); theta = eps(1+K_B alpha); K_c = (1+K_B alpha)/(1-theta).
(G3a): Y0 + theta r + (1/2) K_c Z2 r^2 <= r, with Y0 = K_c * ||delta||_w.
All inputs except the hypotheses are certified values of the companion:
K_N^odd <= 3.622 (w=1/4, 64/160 grid, odd vectors, certified: h1odd/s5_kn_odd_cert.py),
||delta||_w <= 4.75e-6 (certified at nodes, sup bound via Lemma S6 and (H3)).
The full-space bound K_N <= 16.79 is kept for comparison. Exact rational arithmetic, printed as floats.
"""
from fractions import Fraction as F
import math
KN_ODD = F('3.622'); KN_FULL = F('16.79'); delta = F('4.75e-6')

def close(eps, eta, alpha, Z2, KN=KN_ODD):
    KB = KN/(1 - KN*eta)
    t = 1 + KB*alpha
    theta = eps*t
    if theta >= 1: return None
    Kc = t/(1 - theta); Y0 = Kc*delta
    disc = (1-theta)**2 - 2*Kc*Z2*Y0
    if disc <= 0: return dict(KB=KB, theta=theta, Kc=Kc, Y0=Y0, disc=disc)
    sq = math.sqrt(float(disc))
    r_lo = (float(1-theta) - sq)/float(Kc*Z2); r_hi = (float(1-theta) + sq)/float(Kc*Z2)
    return dict(KB=KB, theta=theta, Kc=Kc, Y0=Y0, disc=disc, r=(r_lo, r_hi))

def show(tag, eps, eta, alpha, Z2, KN=KN_ODD):
    d = close(F(eps), F(eta), F(alpha), F(Z2), KN)
    s = ', '.join(f'{k}={float(v):.4g}' for k, v in d.items() if k != 'r')
    print(f'{tag:44s} {s}' + (f', r in [{d["r"][0]:.3g}, {d["r"][1]:.3g}]' if 'r' in d else ', DOES NOT CLOSE'))
    return d

def eps_max(eta, alpha, Z2, KN):
    lo, hi = 0.0, 0.5
    for _ in range(60):
        m = (lo+hi)/2
        dd = close(F(m), F(eta), F(alpha), F(Z2), KN)
        if dd and dd['disc'] > 0: lo = m
        else: hi = m
    return lo

if __name__ == '__main__':
    d = show('paper thresholds, odd: eps .05, eta .01, alpha 1.2, Z2 20', '0.05', '0.01', '1.2', '20')
    show('float values, odd (eps .019, eta .0027, alpha 1.124, Z2 10)', '0.019', '0.0027', '1.124', '10')
    show('full space, eps .019, eta .01, alpha 1.2, Z2 20', '0.019', '0.01', '1.2', '20', KN_FULL)
    print(f'largest eps closing at eta .01, alpha 1.2, Z2 20: odd {eps_max("0.01","1.2","20",KN_ODD):.4f}, full {eps_max("0.01","1.2","20",KN_FULL):.4f}')
    r = 6e-4; sPi = 0.039; sX = 0.5; Ls = 10; L1 = 0.8
    print(f'paper radius r = {r}: in closing interval: {d["r"][0] <= r <= d["r"][1]}; X radius = r/w = {4*r:.2e}')
    print(f'(G3b) Pi: 1e-4 + Ls r + L1 sPi + 1e-3 = {1e-4+Ls*r+L1*sPi+1e-3:.4f} < sPi = {sPi}')
    print(f'(G3b) X : 1e-3 + Ls r + L1 sX + 1e-2 = {1e-3+Ls*r+L1*sX+1e-2:.4f} < sX = {sX}')
    psistar = 0.1/(0.99*0.5)
    print(f'Pi* slopes in [{0.10851-sPi:.5f}, {0.10854+sPi:.5f}] inside (0, psi*={psistar:.4f})')
    print(f'(X+sigma Pi)_N slope >= 0.656 > s_X + sigma s_Pi = {sX+sPi:.3f}')
