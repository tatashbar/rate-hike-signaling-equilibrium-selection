# Problem 7, target (b): the constants of Lemma S39 (supplement, proof of Proposition S20) for a general
# output weight a, computed model (s = 1/2, uniform components), q = 0.
# The proof of Lemma S39 is followed step by step; a enters only through
#   Phi(lam, D) = a D (1-lam)/((1+a) lam - a) - lam (1 - D),   lam0 = lam*(1/2) = sqrt(a/(1+a)),
#   gamma0 = -dPhi/dlam (lam0, s),  PhiD = dPhi/dD (lam0),  k = gamma0/(1-s).
# Arithmetic: mpmath, 40 digits; every bound is evaluated at the endpoint that makes it worst.
# This is high-precision arithmetic, not outward-rounded interval arithmetic.
# Run: python -I p07_sens_constants_a.py > p07_sens_constants_a.out
from mpmath import mp, mpf, sqrt, digamma, euler, quad

mp.dps = 40
beta, kappa = mpf("0.99"), mpf("0.1")
b = beta / kappa
s = mpf(1) / 2

def lam_star(D, a):
    return (a * (1 - 2 * D) + sqrt(a * a * (1 - 2 * D) ** 2 + 4 * a * D * (1 + a) * (1 - D))) / (2 * (1 + a) * (1 - D))

def gam(lam, D, a):          # -dPhi/dlam
    return a * D / ((1 + a) * lam - a) ** 2 + 1 - D

def PhiD_of(lam, a):
    return a * (1 - lam) / ((1 + a) * lam - a) + lam

def constants(a, eps, verbose=False):
    a = mpf(a); eps = mpf(eps)
    lam0 = sqrt(a / (1 + a))
    assert abs(lam_star(s, a) - lam0) < mpf(10) ** -30
    gamma0 = gam(lam0, s, a)
    PhiD = PhiD_of(lam0, a)
    k = gamma0 / (1 - s)
    eps1 = b * eps / 2
    theta = eps1 / (1 - s)
    mbar = b * eps / (1 - s)
    if not (eps1 < s and theta < 1 and mbar < 2):
        return None
    lam_lo, lam_hi = lam_star(s - eps1, a), lam_star(s + eps1, a)
    lamF = a / (1 + a)
    if not (lamF < lam_lo <= lam0 <= lam_hi < 1):
        return None
    # range of gamma over [lam_lo, lam_hi] x [s-eps1, s+eps1]: decreasing in lam, affine in D
    g_lo = min(gam(lam_hi, s - eps1, a), gam(lam_hi, s + eps1, a))
    g_hi = max(gam(lam_lo, s - eps1, a), gam(lam_lo, s + eps1, a))
    c_gamma = max(g_hi - gamma0, gamma0 - g_lo)
    k_lo = (g_lo - 2 * (1 - s) - 2 * eps1) / (1 - s + eps1)
    k_hi = (g_hi - 2 * (1 - s) + 2 * eps1) / (1 - s - eps1)
    if not (k_lo > 0 and k > 3):
        return None
    F = (1 + mbar) / (2 * (1 - s))
    V1 = F * (theta / ((1 - theta) * (k_lo + 1)) + 1 / (k_lo + 1) - 1 / (k_hi + 1))
    V2 = mbar * (2 + mbar) / (4 * (1 - s) * (k - 1)) + 2 * mbar / (k - 2)
    Xi = (c_gamma + eps1) * (F / (k - 1) + V1) + (gamma0 - 1 + s) * (V1 + V2) + mbar / 2
    sig = 2 * PhiD * beta * Xi
    # canonical kernel: J(2), J(1)
    alpha = (k - 1) * mpf(2) ** (1 - k) / ((k - 2) * (k - 3))
    H = digamma(k - 1) + euler                       # int_0^1 (1 - x^(k-2))/(1-x) dx
    J2 = 1 / (k - 3) - alpha * mpf(2) ** (k - 2) * H
    J1 = mpf(1) / (2 * (k - 3)) - alpha * mpf(2) ** (k - 2) * quad(lambda x: (1 - x ** (k - 2)) / (1 - x), [0, mpf(1) / 2])
    Kmin = lam0 / 2 + PhiD * min(J2, 0)
    ok_kernel = (J1 >= 0) and (Kmin > 0)
    factor = beta * lam0 + sig
    out = dict(a=a, eps=eps, lam0=lam0, gamma0=gamma0, PhiD=PhiD, k=k, eps1=eps1, lam_lo=lam_lo, lam_hi=lam_hi,
               g_lo=g_lo, g_hi=g_hi, c_gamma=c_gamma, k_lo=k_lo, k_hi=k_hi, V1=V1, V2=V2, Xi=Xi, sig=sig,
               J1=J1, J2=J2, Kmin=Kmin, ok_kernel=ok_kernel, factor=factor)
    return out

def show(c):
    f = lambda x: mp.nstr(x, 8)
    print("a=%s eps=%s: lam0=%s gamma0=%s PhiD=%s k=%s" % (f(c["a"]), f(c["eps"]), f(c["lam0"]), f(c["gamma0"]), f(c["PhiD"]), f(c["k"])))
    print("   [lam]=[%s, %s] [gamma]=[%s, %s] c_gamma=%s [k_lo,k_hi]=[%s, %s]" % (f(c["lam_lo"]), f(c["lam_hi"]), f(c["g_lo"]), f(c["g_hi"]), f(c["c_gamma"]), f(c["k_lo"]), f(c["k_hi"])))
    print("   V1=%s V2=%s Xi=%s sigma=%s | J(1)=%s J(2)=%s Kmin=%s kernel>0: %s" % (f(c["V1"]), f(c["V2"]), f(c["Xi"]), f(c["sig"]), f(c["J1"]), f(c["J2"]), f(c["Kmin"]), c["ok_kernel"]))
    print("   beta*lam0=%s  factor = beta*lam0 + sigma = %s" % (f(beta * c["lam0"]), f(c["factor"])))

print("== reproduction of the paper's constants at a = 1, eps = 1e-3 ==")
print("   paper: [lam] in [0.7050, 0.7092], [gamma] in [3.333, 3.498], c_gamma < 0.0830, [k] in [4.602, 5.065],")
print("          V1 < 0.01569, V2 < 0.01164, Xi < 0.1063, sigma < 0.29754, factor < 0.99758, J(2) in [-0.09379,-0.09374], J(1) in [0.022166,0.022167], K > 0.2209")
show(constants(1, "1e-3"))
print("   paper at eps = 1e-4: sigma < 0.0290")
show(constants(1, "1e-4"))

print("\n== largest radius eps (on the grid 10^(-j/20)) with factor < 1 and positive canonical kernel ==")
rows = []
for a in ("0.2", "0.25", "0.5", "1", "2", "4", "5", "10", "18", "50", "100", "1000"):
    best = None
    for j in range(40, 200):
        eps = mpf(10) ** (-mpf(j) / 20)
        c = constants(a, eps)
        if c is not None and c["ok_kernel"] and c["factor"] < 1:
            best = c; break
    if best is None:
        print("a=%s: no radius found" % a)
    else:
        show(best)
        rows.append((a, best))
print("\n== summary: a, beta*lam0, radius eps(a), factor at that radius, factor at eps(a)/2 ==")
for a, c in rows:
    c2 = constants(a, c["eps"] / 2)
    print("  a=%-6s beta*lam0=%s  eps=%s  factor=%s  factor(eps/2)=%s" % (a, mp.nstr(beta * c["lam0"], 6), mp.nstr(c["eps"], 4), mp.nstr(c["factor"], 6), mp.nstr(c2["factor"], 6)))
print("\n== small a: the shape argument for the canonical kernel needs k > 3, i.e. a > 1/8 ==")
for a in ("0.1", "0.125", "0.13", "0.15"):
    am = mpf(a); lam0 = sqrt(am / (1 + am)); print("  a=%s: k=%s" % (a, mp.nstr(gam(lam0, s, am) / (1 - s), 8)))
