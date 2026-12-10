# A second computation for the proposition on equilibria with a level (supplement, prop:level).
# Nothing is taken from the programs of level/. The stage outcomes are computed from equations (1)
# of the paper (IS curve, Phillips curve on public information), not from the matrix L.
import math
import numpy as np

beta, kappa, sigma = 0.99, 0.1, 1.0

def uplus(D, a):
    return (2 * D + a + math.sqrt(a * (a + 4 * D * (1 - D)))) / (2 * (1 + a))

def coeffs(q, D, s, rho, a):
    u = uplus(D, a)
    R = (u - D) / (1 - D)
    psi = kappa * (D / s - 1) / (beta * rho)
    chi_u = (R - 1) * beta * rho * psi / kappa
    chi = (q * (1 + sigma * rho * psi) + (1 - q) * chi_u) / (1 - q * rho)
    A = 1 + rho * chi + sigma * rho * psi
    psi_c = kappa * A + beta * rho * psi
    Gval = psi - q * psi_c - (1 - q) * beta * rho * psi * R
    return u, R, psi, chi, A, Gval

def branch_D(q, s, rho, a):
    # zero of G(q, .) on (s, 1), smallest one, by scan and bisection
    xs = np.linspace(s + 1e-9, 1 - 1e-9, 401)
    vals = [coeffs(q, x, s, rho, a)[5] for x in xs]
    for i in range(len(xs) - 1):
        if vals[i] < 0 <= vals[i + 1] or (vals[i] <= 0 < vals[i + 1]):
            lo, hi = xs[i], xs[i + 1]
            for _ in range(80):
                mid = 0.5 * (lo + hi)
                if coeffs(q, mid, s, rho, a)[5] < 0: lo = mid
                else: hi = mid
            return 0.5 * (lo + hi)
    return None

def det_level(q, s, rho, a):
    D = branch_D(q, s, rho, a)
    if D is None: return None, None
    u, R, psi, chi, A, _ = coeffs(q, D, s, rho, a)
    return (1 - q) * (1 - beta * R) - q * sigma * kappa, D

def q0_of(s, rho, a):
    lo, hi = 1e-6, 0.999
    dlo = det_level(lo, s, rho, a)[0]
    # find first q where branch exists and det < 0
    qs = np.linspace(lo, hi, 60)
    prev = None
    for qq in qs:
        d, D = det_level(qq, s, rho, a)
        if d is None: return None
        if d < 0:
            a_, b_ = prev, qq
            for _ in range(40):
                m = 0.5 * (a_ + b_)
                if det_level(m, s, rho, a)[0] > 0: a_ = m
                else: b_ = m
            return 0.5 * (a_ + b_)
        prev = qq
    return None

def qM_of(s, rho, a):
    DM = 1 - rho * (1 - s)
    g0 = coeffs(0.0, DM, s, rho, a)[5]; g1 = coeffs(1.0, DM, s, rho, a)[5]
    # G is affine in q after the factor (1 - q rho) is removed? use bisection on q with D = DM instead
    lo, hi = 0.0, 0.999
    f = lambda q: coeffs(q, DM, s, rho, a)[5]
    if f(lo) * f(hi) > 0: return None, DM
    for _ in range(80):
        m = 0.5 * (lo + hi)
        if f(lo) * f(m) <= 0: hi = m
        else: lo = m
    return 0.5 * (lo + hi), DM

def primitive_test(s_label, rho, a, frac, n=601, tag=""):
    # computed model: e, nu ~ U[-1,1], s = 1/2, type z = e + nu in [-2, 2], M = 2
    s = 0.5; M = 2.0
    q0 = q0_of(s, rho, a); qM, DM = qM_of(s, rho, a)
    D = branch_D(q0, s, rho, a)
    u, R, psi, chi, A, Gv = coeffs(q0, D, s, rho, a)
    B = s * (A + beta * rho * psi / kappa); C = s * (A - 1)
    pibar = (kappa * M / beta) * ((1 - D) - (D - s) * rho / (1 - rho))
    pi0 = frac * pibar; x0 = (1 - beta) * pi0 / kappa
    print("%s rho=%.2f a=%g: q0=%.6f qM=%.6f D(q0)=%.6f DM=%.4f  G=%.1e  pibar=%.5f  pi0=%.5f x0=%.6f" % (tag, rho, a, q0, qM, D, DM, Gv, pibar, pi0, x0))
    Pi = lambda p: psi * p + pi0
    X = lambda p: chi * p + x0
    # Gauss-Legendre in e and nu
    gx, gw = np.polynomial.legendre.leggauss(60)
    E, NU = np.meshgrid(gx, gx, indexing="ij"); W = np.outer(gw, gw) / 4.0
    pmax = rho / (1 - rho)
    worst_fp = 0.0; worst_ic = 0.0; worst_off = 0.0; maxshift = 0.0; nprior = 0
    g = x0 + sigma * pi0
    for p in np.linspace(-pmax * 0.999, pmax * 0.999, 9):
        nprior += 1
        iota = (beta * rho * psi * p + beta * pi0) / kappa
        delta = iota / (1 - D); maxshift = max(maxshift, abs(delta) / M)
        def outcome(sig_i, m, e, nu):
            # equations (1): public expects theta = p + s m
            th_hat = p + s * m
            Ex1 = X(rho * th_hat); Epi1 = Pi(rho * th_hat)
            x = Ex1 + sigma * Epi1 - sig_i + (p + e)
            Ex_pub = Ex1 + sigma * Epi1 - sig_i + th_hat
            pi = beta * Epi1 + kappa * Ex_pub
            return pi, x
        def rate(z):
            return A * p + g + (u + C) * (z - delta) + (1 + C) * delta
        Z = E + NU
        pi_u, x_u = outcome(rate(Z), Z, E, NU)
        Pu = (W * pi_u).sum(); Xu = (W * x_u).sum()
        # constrained period: sigma i = 0, belief = prior
        Ex1 = (W * X(rho * (p + E))).sum(); Epi1 = (W * Pi(rho * (p + E))).sum()
        Xc = Ex1 + sigma * Epi1 + p; Pc = beta * Epi1 + kappa * Xc
        worst_fp = max(worst_fp, abs(q0 * Pc + (1 - q0) * Pu - Pi(p)), abs(q0 * Xc + (1 - q0) * Xu - X(p)))
        # incentives: type z (only z = e + nu matters for the loss), loss pi^2 + varpi (x+nu)^2, varpi = a kappa^2
        zs = np.linspace(-M, M, n)
        def loss(sig_i, m, z):
            th_hat = p + s * m
            Ex1 = X(rho * th_hat); Epi1 = Pi(rho * th_hat)
            xpn = Ex1 + sigma * Epi1 - sig_i + p + z
            pi = beta * Epi1 + kappa * (Ex1 + sigma * Epi1 - sig_i + th_hat)
            return pi * pi + a * kappa * kappa * xpn * xpn
        U = loss(rate(zs), zs, zs)
        # mimic another type
        Lm = loss(rate(zs)[None, :], zs[None, :], zs[:, None])
        worst_ic = max(worst_ic, (U[:, None] - Lm).max())
        # off-path rates, every point belief in [-M, M]
        rlo, rhi = rate(-M), rate(M)
        ms = np.linspace(-M, M, 401)
        for k in range(1, 81):
            for r in (rhi + 0.03 * k * (rhi - rlo) / 4, rlo - 0.03 * k * (rhi - rlo) / 4):
                Lo = loss(r, ms[None, :], zs[:, None])
                worst_off = max(worst_off, (U[:, None] - Lo).max())
    print("   priors %d; largest shift/M %.3f; fixed-point defect %.2e; best gain from mimicking %.2e; best gain off path under any point belief %.2e" % (nprior, maxshift, worst_fp, worst_ic, worst_off))
    return q0, D

print("== q0 against qM (s = 1/2, beta = 0.99, kappa = 0.1, sigma = 1) ==")
for rho, a in [(0.5, 1), (0.5, 4), (0.5, 10), (0.7, 1), (0.7, 4), (0.7, 10)]:
    q0 = q0_of(0.5, rho, a); qM, DM = qM_of(0.5, rho, a)
    dM = (1 - qM) * (1 - beta * (uplus(DM, a) - DM) / (1 - DM)) - qM * sigma * kappa if qM else float("nan")
    print("rho=%.2f a=%4g  q0=%s  qM=%s  det(I-L) at (qM, DM) = %+.6f" % (rho, a, "%.6f" % q0 if q0 else "none", "%.6f" % qM if qM else "none", dM))

print("== from the primitive equations ==")
primitive_test("1/2", 0.5, 10, 0.9, tag="[inside (d)]")
primitive_test("1/2", 0.5, 10, -0.5, tag="[inside (d)]")
primitive_test("1/2", 0.5, 10, 1.0, tag="[edge]")
primitive_test("1/2", 0.5, 10, 1.3, tag="[outside: pi0 > pibar]")
primitive_test("1/2", 0.5, 4, 0.9, tag="[inside (d)]")
# control: same construction away from q0
print("== control: affine with level at q != q0 ==")
s, rho, a = 0.5, 0.5, 10
q0 = q0_of(s, rho, a)
for dq in (-0.02, 0.02):
    q = q0 + dq; D = branch_D(q, s, rho, a)
    u, R, psi, chi, A, _ = coeffs(q, D, s, rho, a)
    pi0 = 0.01; x0 = (1 - beta) * pi0 / kappa
    L11 = (1 - q) * beta * R + q * (beta + kappa * sigma); L12 = q * kappa
    L21 = -(1 - q) * (beta / kappa) * (1 - u) / (1 - D) + q * sigma; L22 = q
    print("q = q0 %+.2f: level map sends (pi0, x0) = (%.5f, %.6f) to (%.5f, %.6f)" % (dq, pi0, x0, L11 * pi0 + L12 * x0, L21 * pi0 + L22 * x0))
