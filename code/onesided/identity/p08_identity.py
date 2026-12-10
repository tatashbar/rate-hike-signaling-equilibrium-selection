# Problem 8(b): symbolic check of the identity used for the gap at the end type.
# F = r_FI - r, local IC r' = psi/phi. Claim: d(F^2)/dm = (2a/(1+a)) * (F + Delta*D_l/(1+a)).
# Also the gain along a mixture of lo and t at an anchored prior (Problem 8(c)).
import sympy as sp

H, G, Hp, Gp, m, r, a = sp.symbols("H G Hp Gp m r a", real=True)
P = H - r; Q = m + G - r
phi = P + a * Q; psi = Hp * P + a * Gp * Q
rFI = (H + a * (m + G)) / (1 + a)
F = rFI - r
rFIp = (Hp + a * (1 + Gp)) / (1 + a)
lhs = 2 * F * (rFIp - psi / phi)
Delta = m + G - H; Dl = Hp - Gp
rhs = 2 * a / (1 + a) * (F + Delta * Dl / (1 + a))
print("d(F^2)/dm - claimed =", sp.simplify(lhs - rhs))
print("phi - (1+a)F =", sp.simplify(phi - (1 + a) * F))

# 8(c): anchor at lo, P = -aQ. Mixture belief (1-s) delta_lo + s delta_t at rate r(lo) - eta.
Qs, eta, s, dH, dG = sp.symbols("Q eta s dH dG", real=True)
Ps = -a * Qs
g = Ps**2 + a * Qs**2 - (Ps + eta + s * dH) ** 2 - a * (Qs + eta + s * dG) ** 2
claim = 2 * a * Qs * s * (dH - dG) - (eta + s * dH) ** 2 - a * (eta + s * dG) ** 2
print("gain of lo along the mixture - claimed =", sp.simplify(sp.expand(g - claim)))
