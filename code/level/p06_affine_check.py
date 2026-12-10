# Problem 6(ii): check from the primitive equations (1) of the paper that at q = q0 the
# model with bounded uniform shocks has stationary equilibria with affine outcome functions
#   Pi(p) = psi p + pi0,   X(p) = chi p + x0,   x0 = (1 - beta) pi0 / kappa,   pi0 != 0,
# whose stage play is the conventional linear play of the shifted stage game (D1 play, Lemma S1).
# Nothing here uses the matrix L: the fixed-point property is tested by direct averaging.
# Run: python -I p06_affine_check.py > p06_affine_check.out
import numpy as np
from scipy.optimize import brentq

beta, kappa, sigma = 0.99, 0.1, 1.0

def u_plus(D, a): return (2 * D + a + np.sqrt(a * (a + 4 * D * (1 - D)))) / (2 * (1 + a))
def Rfun(D, a):   return 1.0 if abs(1 - D) < 1e-13 else (u_plus(D, a) - D) / (1 - D)
def psi_of(D, s, rho): return kappa * (D / s - 1) / (beta * rho)
def G0(D, s, rho, a): return psi_of(D, s, rho) * (1 - beta * rho * Rfun(D, a))
def G1(D, s, rho, a): return psi_of(D, s, rho) * ((1 - rho) * (1 - beta * rho) - sigma * kappa * rho) - kappa
def q_of_D(D, s, rho, a): return G0(D, s, rho, a) / (G0(D, s, rho, a) - G1(D, s, rho, a))
def D_of_q(q, s, rho, a):
    return brentq(lambda D: (1 - q) * G0(D, s, rho, a) + q * G1(D, s, rho, a), s, 1.0, xtol=1e-15)
def q_star(s, rho):
    return (1 - s) * (1 - beta * rho) / (rho * (s * beta + (1 - s) * (1 - beta * rho + sigma * kappa)))
def crit(q, s, rho, a):
    D = D_of_q(q, s, rho, a)
    return (1 - q) * (1 - beta * Rfun(D, a)) - q * sigma * kappa
def q0_of(s, rho, a):
    qs = q_star(s, rho)
    lo_, hi_ = 1e-9, qs * (1 - 1e-12)
    if crit(lo_, s, rho, a) * crit(hi_, s, rho, a) > 0:
        return None
    return brentq(lambda q: crit(q, s, rho, a), lo_, hi_, xtol=1e-15)

def check(s_num, s_den, rho, a, frac_pi0, q_shift=0.0):
    """shocks: e = sum of n1 uniforms on [-1,1], nu = sum of n2, s = n1/(n1+n2)."""
    n1, n2 = s_num, s_den - s_num
    s = n1 / (n1 + n2)
    M = n1 + n2                      # type z = e + nu in [-M, M]
    q0 = q0_of(s, rho, a)
    q = q0 + q_shift
    D = D_of_q(q, s, rho, a); u = u_plus(D, a)
    DM = 1 - rho * (1 - s); qM = q_of_D(DM, s, rho, a)
    psi = psi_of(D, s, rho); chi = psi * (1 - beta * rho) / kappa
    A = 1 + rho * chi + sigma * rho * psi
    B = s * (A + beta * rho * psi / kappa); C = s * (A - 1)
    assert abs((B - C) - D) < 1e-12
    Pbar = rho * n1 / (1 - rho)      # reachable priors |p| < Pbar
    pi0_max = kappa * M * ((1 - D) - (D - s) * rho / (1 - rho)) / beta
    pi0 = frac_pi0 * pi0_max
    x0 = (1 - beta) * pi0 / kappa
    g = x0 + sigma * pi0
    c = u + C
    varpi = a * kappa ** 2

    def delta(p): return (beta * rho * psi * p + beta * pi0) / (kappa * (1 - D))
    def rate(z, p):       # sigma * i
        d = delta(p)
        return A * p + g + c * (z - d) + (1 + C) * d
    def outcomes(si, m, z, p):
        """primitive equations: si = sigma*i, m = public mean of z, z = e+nu actual. returns pi, x+nu."""
        Eth = p + s * m
        Epi1 = psi * rho * Eth + pi0
        Ex1 = chi * rho * Eth + x0
        EPx = Ex1 - si + sigma * Epi1 + Eth
        pi = beta * Epi1 + kappa * EPx
        xnu = Ex1 - si + sigma * Epi1 + p + z
        return pi, xnu
    def loss(si, m, z, p):
        pi, xnu = outcomes(si, m, z, p)
        return pi ** 2 + varpi * xnu ** 2

    print("\ns=%d/%d rho=%.2f a=%g: q0=%.6f (qM=%.6f, q*=%.6f) q used=%.6f D=%.6f DM=%.4f u=%.6f"
          % (s_num, s_den, rho, a, q0, qM, q_star(s, rho), q, D, DM, u))
    print("  psi=%.6f chi=%.6f; pi0_max=%.6f; pi0=%.6f x0=%.6f" % (psi, chi, pi0_max, pi0, x0))
    zs = np.linspace(-M, M, 801)
    worst_shift = 0; worst_ic = 0; worst_off = np.inf; worst_fp = 0; worst_fx = 0
    for p in np.linspace(-0.999 * Pbar, 0.999 * Pbar, 9):
        d = delta(p)
        worst_shift = max(worst_shift, abs(d) / M)          # <= 1: shifted interval contains 0
        # (1) incentive compatibility on path: type z mimicking z'
        Lmat = loss(rate(zs[None, :], p), zs[None, :], zs[:, None], p)
        own = np.diag(Lmat)
        worst_ic = max(worst_ic, (own - Lmat.min(axis=1)).max())
        # (2) off-path rates: every belief m in [-M, M], every type (belief-free deterrence, Lemma S1)
        r_lo, r_hi = rate(-M, p), rate(M, p)
        for dr in np.concatenate([np.logspace(-5, 1, 40)]):
            for si in (r_hi + dr, r_lo - dr):
                Loff = loss(si, zs[None, ::10], zs[:, None], p)        # types x beliefs
                worst_off = min(worst_off, (Loff - own[:, None]).min())
        # (3) fixed point by direct averaging over (e, nu)
        # unconstrained: outcomes are affine in z and nu; E z = E nu = 0, so averaging = evaluate at z = 0
        # (done numerically on a product grid of uniforms to avoid using that fact)
        rng = np.random.default_rng(0)
        e = rng.uniform(-1, 1, (200000, n1)).sum(axis=1)
        nu = rng.uniform(-1, 1, (200000, n2)).sum(axis=1)
        e = np.concatenate([e, -e]); nu = np.concatenate([nu, -nu])    # antithetic: exact for affine maps
        z = e + nu
        pi_u, xnu_u = outcomes(rate(z, p), z, z, p)
        Pi_u = pi_u.mean(); X_u = (xnu_u - nu).mean()
        # constrained: si = 0, nothing learned (public mean of theta is p), actual theta = p + e
        Epi1 = psi * rho * p + pi0; Ex1 = chi * rho * p + x0
        x_c = Ex1 + sigma * Epi1 + p + e
        Pi_c = beta * Epi1 + kappa * (Ex1 + sigma * Epi1 + p)
        X_c = x_c.mean()
        worst_fp = max(worst_fp, abs(q * Pi_c + (1 - q) * Pi_u - (psi * p + pi0)))
        worst_fx = max(worst_fx, abs(q * X_c + (1 - q) * X_u - (chi * p + x0)))
    print("  max |shift|/M over reachable priors = %.4f (<=1 needed)" % worst_shift)
    print("  on-path IC: max gain from mimicking = %.2e" % worst_ic)
    print("  off-path: min over rates, types, beliefs of (loss - equilibrium loss) = %.3e (>=0 needed)" % worst_off)
    print("  fixed point: max |T Pi - Pi| = %.2e, max |T X - X| = %.2e   (pi0 = %.5f)" % (worst_fp, worst_fx, pi0))
    return worst_fp

print("=== at q = q0: affine equilibria with a level pi0 != 0 ===")
check(1, 2, 0.5, 10.0, 0.9)
check(1, 2, 0.5, 10.0, -0.5)
check(1, 2, 0.5, 4.0, 0.9)
check(1, 2, 0.7, 10.0, 0.9)
print("\n=== control: same construction at q != q0 must NOT be a fixed point ===")
check(1, 2, 0.5, 10.0, 0.9, q_shift=0.02)
check(1, 2, 0.5, 10.0, 0.9, q_shift=-0.02)
print("\n=== control: pi0 = 0 at q != q0 is a fixed point (the linear equilibrium of Theorem 8) ===")
check(1, 2, 0.5, 10.0, 0.0, q_shift=0.02)

def crit_D(D, s, rho, a):
    q = q_of_D(D, s, rho, a)
    return (1 - q) * (1 - beta * Rfun(D, a)) - q * sigma * kappa
def q0_all(s, rho, a, n=20001):
    """all solutions of the level equation on the branch, parametrized by D in (s, 1): list of (D0, q0)."""
    Ds = np.linspace(s, 1.0, n)[1:-1]
    c = np.array([crit_D(D, s, rho, a) for D in Ds]); out = []
    for k in np.nonzero(c[:-1] * c[1:] < 0)[0]:
        D0 = brentq(lambda D: crit_D(D, s, rho, a), Ds[k], Ds[k + 1], xtol=1e-15)
        out.append((D0, q_of_D(D0, s, rho, a)))
    return out

print("\n=== solutions q0 of the level equation along the branch (scan in D on (s, 1)); qM, q* ===")
print("    'none': no solution with D < 1.  '(q0 > q*)': the solution lies where the branch runs above q*.")
for s in (0.07, 0.2, 1 / 3, 0.5, 0.8, 0.95):
    for rho in (0.5, 0.7, 0.8, 0.9):
        row = []
        for a in (0.5, 1.0, 4.0, 5.0, 10.0, 18.0):
            DM = 1 - rho * (1 - s)
            qM = q_of_D(DM, s, rho, a)
            G1M = G1(DM, s, rho, a)
            if not (G1M < 0): qM = np.inf
            sol = q0_all(s, rho, a); qs = q_star(s, rho)
            if not sol:
                row.append("a=%g: none" % a)
            else:
                row.append("a=%g: " % a + "; ".join("q0=%.4f %s qM=%.4f%s" % (q0, "<" if q0 < qM else ">", qM, " (q0 > q*)" if q0 > qs else "") for D0, q0 in sol))
        print("  s=%.3f rho=%.1f q*=%.4f | " % (s, rho, q_star(s, rho)) + " | ".join(row))
