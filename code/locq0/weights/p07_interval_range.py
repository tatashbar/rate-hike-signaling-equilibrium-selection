# Problem 7(B): Lemma S39 for every output weight a in [A_LO, A_HI], radius eps(a) = CRAD/(1+a),
# with outward-rounded interval arithmetic (mpmath.iv). Computed model: s = 1/2, beta = 0.99, kappa = 0.1.
# The range of a is covered by boxes [a_j, a_j * RATIO]; on each box every constant of the lemma is enclosed
# for all a in the box and eps = CRAD/(1+a). Differences of nearly equal quantities are avoided by using
# mean-value bounds (see p07_uniqueness_q0.md, Section E).
# Output: the largest upper bound of the factor beta*lam0 + sigma over all boxes, and the smallest lower
# bounds of the quantities that must be positive.
# Run: python -I p07_interval_range.py CRAD A_LO A_HI RATIO > p07_interval_range.out
import sys
from mpmath import iv, mpf

iv.dps = 30
CRAD = sys.argv[1] if len(sys.argv) > 1 else "0.0013"
A_LO = sys.argv[2] if len(sys.argv) > 2 else "0.2"
A_HI = sys.argv[3] if len(sys.argv) > 3 else "100"
RATIO = sys.argv[4] if len(sys.argv) > 4 else "1.002"

I = iv.mpf
beta = I("0.99"); kappa = I("0.1"); b = beta / kappa
half = I(1) / 2
NTERMS = 400

def hull(x, y):
    return I([min(x.a, y.a), max(x.b, y.b)])

def absup(x):               # upper bound of |x| as a point interval
    return I(max(abs(x.a), abs(x.b)))

def H_enclosure(p):
    """H_p = sum_{n>=1} p/(n(n+p)) for p > 0 (= int_0^1 (1-t^p)/(1-t) dt)."""
    sm = I(0)
    for n in range(1, NTERMS + 1):
        sm += p / (n * (n + p))
    tail = hull(iv.log(1 + p / (NTERMS + 1)), iv.log(1 + p / NTERMS))
    return sm + tail

def Ihalf_enclosure(p):
    """int_0^{1/2} (1-x^p)/(1-x) dx = sum_{n>=0} [2^-(n+1)/(n+1) - 2^-(n+p+1)/(n+p+1)], p > 0."""
    sm = I(0)
    N = 90
    for n in range(0, N):
        sm += I(2) ** (-(n + 1)) / (n + 1) - iv.exp(-(n + p + 1) * iv.log(2)) / (n + p + 1)
    tail = I([0, 1]) * I(2) ** (-N)       # remaining terms are in [0, 2^-(n+1)], sum <= 2^-N
    return sm + tail

def box(a):
    """a: interval. Returns dict of enclosures valid for every a in the box, eps = CRAD/(1+a)."""
    eps = I(CRAD) / (1 + a)
    eps1 = b * eps / 2
    theta = 2 * eps1                 # eps1/(1-s)
    mbar = 2 * b * eps
    sa = iv.sqrt(a); s1 = iv.sqrt(1 + a)
    lam0 = sa / s1
    lamF = a / (1 + a)
    w0 = sa / (s1 + sa)                        # (1+a) lam0 - a
    gamma0 = (s1 + sa) ** 2 / 2 + half
    one_m_lam0 = 1 / ((1 + a) * (1 + lam0))
    PhiD = a * one_m_lam0 / w0 + lam0
    k = 2 * gamma0
    # D-range and an enclosure of lam*(D) on it
    D = half + I([-1, 1]) * absup(eps1)
    lamst = (a * (1 - 2 * D) + iv.sqrt(a * a * (1 - 2 * D) ** 2 + 4 * a * D * (1 + a) * (1 - D))) / (2 * (1 + a) * (1 - D))
    # derivative of lam* in D: -Psi_D/Psi_lam at (lam*(D), D)
    Psi_D = a * (1 - 2 * lamst) + (1 + a) * lamst ** 2
    Psi_l = a * (1 - 2 * D) + 2 * (1 + a) * (D - 1) * lamst
    assert Psi_l.b < 0, "Psi_lambda not negative"
    Llam = absup(Psi_D / Psi_l)
    dlam = Llam * absup(eps1)                  # |lam*(D) - lam0| <= dlam on the D-range
    lam = lam0 + I([-1, 1]) * dlam             # contains [lam_lo, lam_hi]
    w = lam - a * (1 - lam)                    # (1+a) lam - a on the lambda-range
    assert w.a > 0 and lam.b < 1 and lam.a > lamF.b, "lambda range leaves the band"
    gam_l = 2 * a * D * (1 + a) / w ** 3       # |d gamma / d lam|
    gam_D = a / w ** 2 - 1
    c_gamma = absup(gam_l) * dlam + absup(gam_D) * absup(eps1)     # |gamma - gamma0| on the range
    k_lo = (gamma0 - c_gamma - 1 - 2 * eps1) / (half + eps1)
    k_hi_minus_k_lo = (c_gamma + 2 * eps1 * gamma0) / (I(1) / 4 - eps1 ** 2)
    F = (1 + mbar)                                               # (1+mbar)/(2(1-s))
    V1 = F * (theta / ((1 - theta) * (k_lo + 1)) + k_hi_minus_k_lo / ((k_lo + 1) ** 2))
    V2 = mbar * (2 + mbar) / (2 * (k - 1)) + 2 * mbar / (k - 2)
    Xi = (c_gamma + eps1) * (F / (k - 1) + V1) + (gamma0 - half) * (V1 + V2) + mbar / 2
    sig = 2 * PhiD * beta * Xi
    factor = beta * lam0 + sig
    # canonical kernel
    pre = (k - 1) / (2 * (k - 2))              # alpha 2^(k-2) (k-3)
    J2 = (1 - pre * H_enclosure(k - 2)) / (k - 3)
    J1 = (half - pre * Ihalf_enclosure(k - 2)) / (k - 3)
    Kmin = lam0 / 2 + PhiD * (I(min(J1.a, 0)) + I(min(J2.a, 0)))
    return dict(factor=factor, k=k, k_lo=k_lo, Kmin=Kmin, J1=J1, J2=J2, eps1=eps1, theta=theta, mbar=mbar,
                sig=sig, c_gamma=c_gamma, lam=lam, lamF=lamF, eps=eps)

a_lo = mpf(A_LO); a_hi = mpf(A_HI); ratio = mpf(RATIO)
worst = dict(factor=-1, k_lo=1e9, Kmin=1e9, k=1e9, band=1e9, J1=1e9)
nb = 0; fails = 0
x = a_lo
samples = []
while x < a_hi:
    y = min(x * ratio, a_hi)
    A = I([x, y])
    c = box(A)
    ok = (c["factor"].b < 1 and c["k_lo"].a > 0 and c["k"].a > 3 and c["Kmin"].a > 0
          and c["eps1"].b < 0.5 and c["theta"].b < 1 and c["mbar"].b < 2)
    if not ok:
        fails += 1
        if fails <= 5:
            print("BOX FAILS a in [%s, %s]: factor<=%s k_lo>=%s Kmin>=%s" % (x, y, c["factor"].b, c["k_lo"].a, c["Kmin"].a))
    worst["factor"] = max(worst["factor"], c["factor"].b)
    worst["k_lo"] = min(worst["k_lo"], c["k_lo"].a)
    worst["Kmin"] = min(worst["Kmin"], c["Kmin"].a)
    worst["k"] = min(worst["k"], c["k"].a)
    worst["J1"] = min(worst["J1"], c["J1"].a)
    worst["band"] = min(worst["band"], c["lam"].a - c["lamF"].b, 1 - c["lam"].b)
    if nb % 250 == 0:
        samples.append((x, c))
    nb += 1
    x = y
print("radius eps(a) = %s/(1+a), a in [%s, %s], %d boxes of ratio %s, %d-digit interval arithmetic" % (CRAD, A_LO, A_HI, nb, RATIO, iv.dps))
print("boxes failing: %d" % fails)
print("largest upper bound of the factor beta*lam0 + sigma: %s" % worst["factor"])
print("smallest lower bounds: k_lo >= %s ; k >= %s (must exceed 3) ; K >= %s ; J(1) >= %s ; distance of the lambda range from the band edges >= %s"
      % (worst["k_lo"], worst["k"], worst["Kmin"], worst["J1"], worst["band"]))
print("samples (left end of box: eps, c_gamma<=, sigma<=, factor<=, J(2) in):")
for x, c in samples:
    print("  a=%s: eps<=%s c_gamma<=%s sigma<=%s factor<=%s J2 in [%s, %s]" % (
        mpf(x), mpf(c["eps"].b), mpf(c["c_gamma"].b), mpf(c["sig"].b), mpf(c["factor"].b), mpf(c["J2"].a), mpf(c["J2"].b)))
