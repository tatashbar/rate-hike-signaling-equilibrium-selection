# Table 3 of the paper with more digits (own computation; functions from t1_dynamic are re-typed to keep this file standalone)
import math
beta, kappa, sigma, rho, a = 0.99, 0.1, 1.0, 0.8, 1.0
def uplus(D): return (2*D + a + math.sqrt(a*(a + 4*D*(1-D))))/(2*(1+a))
def G(q, D, s):
    u = uplus(D); psi = kappa*(D/s - 1)/(beta*rho); y = 1 - D
    R = 1 - 2*y/(2*y + a + math.sqrt(a*(a + 4*y*(1-y))))
    return (1-q)*psi*(1 - beta*rho*R) + q*(psi*((1-rho)*(1-beta*rho) - sigma*kappa*rho) - kappa)
for s in (0.07, 0.2, 1/3):
    for q in (0.02, 0.265):
        lo, hi = s, 1.0
        for _ in range(200):
            m = 0.5*(lo+hi)
            if G(q, m, s) < 0: lo = m
            else: hi = m
        D = 0.5*(lo+hi); u = uplus(D); psi = kappa*(D/s - 1)/(beta*rho); chi = psi*(1-beta*rho)/kappa
        A = 1 + rho*chi + sigma*rho*psi; C = s*(A-1); B = D + C; c = u + C
        print("s=%.4f q=%.3f D=%.6f u=%.6f C=%.6f c=%.5f ratio=%.5f dExt=%.5f dEpi1=%.6f dEx1=%.6f growth=%.5f" %
              (s, q, D, u, C, c, 1 - B/c, s-u, s*rho*psi, s*rho*chi, u - s + s*rho*chi))
