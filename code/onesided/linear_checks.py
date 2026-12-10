"""Exact (sympy) checks of the algebra used in FLOOR.tex for the linear frozen-rate model, and float checks of the
expected-rate identity along the computed one-sided solutions.
Run: python3 -I linear_checks.py"""
import sys, os, json, glob
import sympy as sp
import numpy as np
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)

b, r, k, sg, s, a, q, D = sp.symbols('beta rho kappa sigma s a q D', positive=True)
u = sp.Symbol('u', positive=True)
psi = k * (D / s - 1) / (b * r)                      # paper eq. (coeffs): D = s(1 + beta rho psi/kappa)
chi = sp.Symbol('chi')
A = 1 + r * chi + sg * r * psi
R = (D - u) / (D - 1)
psi_u = b * r * psi * R; chi_u = (1 - u) * b * r * psi / (k * (D - 1))
psi_c = k * A + b * r * psi; chi_c = A
# expected scaled rate in an unconstrained period: E[sigma i | p] = A p + (1-u) delta, delta = iota/(1-D), iota = beta rho psi p/kappa
k_u = A + (1 - u) * (b * r * psi / k) / (1 - D)
print('1. frozen block minus unconstrained block equals kappa (resp. 1) times the unconstrained rate loading:')
print('   psi_c - psi_u - kappa k_u =', sp.simplify(psi_c - psi_u - k * k_u))
print('   chi_c - chi_u - k_u       =', sp.simplify(chi_c - chi_u - k_u))
# so Pi = Pi_u + q kappa (I_u - I_c) with I_c = 0 (freeze): psi = psi_u + q kappa k_u, chi = chi_u + q k_u
fp = sp.simplify((psi - q * psi_c - (1 - q) * psi_u) - (psi - psi_u - q * k * k_u))
print('   fixed point psi = q psi_c + (1-q) psi_u  <=>  psi - psi_u = q kappa k_u :', fp)
# 2. C = s(A-1) = s rho (chi + sigma psi) and, at a fixed point, chi = psi (1 - beta rho)/kappa (Lemma C), so
Cfix = sp.simplify((s * (A - 1)).subs(chi, psi * (1 - b * r) / k))
print('2. C at a fixed point = s rho psi (1 - beta rho + sigma kappa)/kappa:', sp.simplify(Cfix - s * r * psi * (1 - b * r + sg * k) / k))
# 3. Non-linear version: with Y = X + sigma Pi and Pi = beta A Pi + kappa X (Prop PC), Y' = ((1+sigma kappa) Pi' - beta rho A(Pi'))/kappa.
P1, AP1 = sp.symbols('Piprime APiprime')
Xp = (P1 - b * r * AP1) / k
print('3. Y\' - ((1+sigma kappa)Pi\' - beta rho A Pi\')/kappa =', sp.simplify(Xp + sg * P1 - ((1 + sg * k) * P1 - b * r * AP1) / k))
print('   linear Pi (A Pi\' = Pi\' = psi): Y\' =', sp.factor(((1 + sg * k) * psi - b * r * psi) / k), '(>0 iff psi>0)')
# 4. Deep-floor reading: a constant rate -phi0 in constrained periods adds constants only. Write Pi = pi0 + psi p, X = x0 + chi p,
# I_u = i0 + k_u p, I_c = -phi0. The slope equations are those of the freeze; the constants solve a separate linear system.
pi0, x0, i0, phi0 = sp.symbols('pi0 x0 i0 phi0')
# identity X = Xbar + sigma Pibar + p - I, Pi = beta Pibar + kappa X with Xbar = x0 + chi rho p, Pibar = pi0 + psi rho p:
p = sp.Symbol('p')
Ifun = (1 - q) * (i0 + k_u * p) + q * (-phi0)
eqX = sp.expand((x0 + chi * r * p) + sg * (pi0 + psi * r * p) + p - Ifun - (x0 + chi * p))
eqP = sp.expand(b * (pi0 + psi * r * p) + k * (x0 + chi * p) - (pi0 + psi * p))
print('4. slope equations (coefficients on p) do not contain phi0, pi0, x0, i0:',
      all(not (sp.Poly(e, p).coeff_monomial(p).free_symbols & {phi0, pi0, x0, i0}) for e in (eqX, eqP)))
# 5. Max rule: S(p) = E[(-phi - k p - c z)^+] has S'' = (k^2/c) f_z((-phi - k p)/c)
z, kk, c, phi = sp.symbols('z k c phi', positive=True)
f = sp.Function('f')
S = sp.Integral((-phi - kk * p - c * z) * f(z), (z, -sp.oo, (-phi - kk * p) / c))
S2 = sp.simplify(sp.diff(S.doit(), p, 2)) if False else None
# do it by Leibniz by hand: S' = -k F((-phi-kp)/c), S'' = (k^2/c) f((-phi-kp)/c)
Sp = sp.diff(S, p)
print('5. S\'(p) =', sp.simplify(Sp.doit()))
print('   S\'\'(p) =', sp.simplify(sp.diff(Sp.doit(), p)))

# 6. Float check: identity X = Xbar + sigma Pibar + p - I along the computed solutions
import onesided as O
print('6. expected-rate identity along computed solutions (max |residual| over priors):')
for fn in sorted(glob.glob(os.path.join(HERE, 'out', 'sol_*.json'))):
    J = json.load(open(fn)); P = J['params']
    m = O.Model(P['n1'], P['n2'], P['rho'], P['kappa'], P['sigma'], P['a'], tuple(P['grid']))
    ps = m.ps; Pi = np.array(J['Pi']); X = np.array(J['X'])
    Pib = np.array([m.we @ np.interp(m.rho * (pp + m.es), ps, Pi) for pp in ps]); Xb = np.array([m.we @ np.interp(m.rho * (pp + m.es), ps, X) for pp in ps])
    I = (1 - P['q']) * np.array(J['Iu']) + P['q'] * np.array(J['Ic'])
    resX = np.abs(X - (Xb + m.sig * Pib + ps - I)).max(); resP = np.abs(Pi - (O.beta * Pib + m.kap * X)).max()
    print('   %-45s  X: %.2e   Pi (Prop PC): %.2e' % (os.path.basename(fn), resX, resP))
