"""l4_rig: rigorous outward enclosures of exp, log, log1p, expm1 on float64 arrays (CLOSE45.md, S4).

No transcendental library function is called.  The only operations used are
  * IEEE-754 binary64 +, -, *, / in round-to-nearest, each followed by np.nextafter one step outward
    (valid because a correctly rounded result is within half a unit of the exact value);
  * np.frexp / np.ldexp, which are exact for the (normal) arguments and results that occur here;
  * exact rational constants (fractions.Fraction), converted to floats by exact comparison.
Every function returns (lo, hi) with lo <= f(x) <= hi for each float x, by the truncated series below and
their explicit remainder bounds (CLOSE45.md, Lemma R):
  exp:   x = k ln2 + r (Cody-Waite, ln2 = L2A + L2B, L2A with 32 bits), |r| <= 0.36,
         e^r = sum_{j<=18} r^j/j! + R,   |R| <= 0.36^19/19! e^0.36;
  log:   x = m 2^e, m in [1/sqrt2, sqrt2), log m = 2 atanh(u), u = (m-1)/(m+1), |u| <= 0.1716,
         2 atanh(u) = 2u (sum_{k<=12} u^{2k}/(2k+1) + rho),   0 <= rho <= w^13/(27 (1-w)), w = 0.1716^2;
  log1p: t in [-1/4, 3/8]: log1p(t) = 2 atanh(t/(2+t)) (|u| <= 0.158); otherwise log(1+t) with 1+t enclosed;
  expm1: |x| <= 0.36: expm1(x) = x (sum_{j<=17} x^j/(j+1)! + rho), |rho| <= 0.36^18/19! e^0.36; otherwise exp - 1.
ln2 itself is enclosed by 2 atanh(1/3) = 2 sum (1/3)^{2k+1}/(2k+1) with its geometric tail (exact rationals).

Run as a script (python3 -B -I l4_rig.py [N]) for a self-test against 50-digit mpmath (a bug check, not part of
the proof); writes l4_rig.out.
"""
import numpy as np
from fractions import Fraction as Fr
from math import factorial

NINF, PINF = -np.inf, np.inf


def dn(x):
    return np.nextafter(x, NINF)


def up(x):
    return np.nextafter(x, PINF)


def fr_lo(q):
    """largest float found <= q (exact comparison)."""
    v = float(q)
    while Fr(v) > q:
        v = float(np.nextafter(v, NINF))
    return v


def fr_hi(q):
    v = float(q)
    while Fr(v) < q:
        v = float(np.nextafter(v, PINF))
    return v


# ------------------------------------------------------------------ constants (exact rationals)
def _ln2_enclosure(K=40):
    s = Fr(0)
    for k in range(K + 1):
        s += Fr(1, (2 * k + 1) * 3 ** (2 * k + 1))
    tail = Fr(1, (2 * K + 3) * 3 ** (2 * K + 3)) / (1 - Fr(1, 9))
    return 2 * s, 2 * (s + tail)          # ln2 in [lo, hi]


LN2_LO_Q, LN2_HI_Q = _ln2_enclosure()
L2LO, L2HI = fr_lo(LN2_LO_Q), fr_hi(LN2_HI_Q)
_L2A_Q = Fr((LN2_LO_Q.numerator * 2 ** 32) // LN2_LO_Q.denominator, 2 ** 32)   # 32 significant bits
L2A = float(_L2A_Q); assert Fr(L2A) == _L2A_Q
L2B_LO, L2B_HI = fr_lo(LN2_LO_Q - _L2A_Q), fr_hi(LN2_HI_Q - _L2A_Q)
INV_LN2 = 1.4426950408889634                  # any float: only chooses the integer k

NE = 18                                        # exp: degree
RMAX = Fr(36, 100)
EXP_C = [(fr_lo(Fr(1, factorial(j))), fr_hi(Fr(1, factorial(j)))) for j in range(NE + 1)]
# e^0.36 <= 1.44 (since e^0.36 < 1 + 0.36 + 0.36^2/2 * 1/(1 - 0.36/3) = 1.4336...)
EXP_REM = fr_hi(RMAX ** (NE + 1) / factorial(NE + 1) * Fr(144, 100))
NM = 17                                        # expm1: degree of Q
EM1_C = [(fr_lo(Fr(1, factorial(j + 1))), fr_hi(Fr(1, factorial(j + 1)))) for j in range(NM + 1)]
EM1_REM = fr_hi(RMAX ** (NM + 1) / factorial(NM + 2) * Fr(144, 100))
KL = 12                                        # atanh: number of terms - 1
UMAX = Fr(1716, 10000)                         # (sqrt2 - 1)/(sqrt2 + 1) = 0.171572...
WMAX = UMAX ** 2
AT_C = [(fr_lo(Fr(1, 2 * k + 1)), fr_hi(Fr(1, 2 * k + 1))) for k in range(KL + 1)]
AT_REM = fr_hi(WMAX ** (KL + 1) / ((2 * KL + 3) * (1 - WMAX)))
SQRT_HALF = 0.7071067811865476                 # threshold only (any float near 1/sqrt2 with |u| <= UMAX)


def _horner_point(coef, r):
    """enclosure [lo, hi] of sum_j c_j r^j for a float array r (exact point), coefficients as intervals."""
    lo = np.full(r.shape, coef[-1][0]); hi = np.full(r.shape, coef[-1][1])
    pos = r >= 0
    for cl, ch in reversed(coef[:-1]):
        a = lo * r; b = hi * r
        plo = dn(np.where(pos, a, b)); phi = up(np.where(pos, b, a))
        lo = dn(plo + cl); hi = up(phi + ch)
    return lo, hi


def _horner_pos(coef, wlo, whi):
    """enclosure of sum c_j w^j, c_j > 0, for w in [wlo, whi], 0 <= wlo."""
    lo = np.full(wlo.shape, coef[-1][0]); hi = np.full(whi.shape, coef[-1][1])
    for cl, ch in reversed(coef[:-1]):
        lo = dn(dn(lo * wlo) + cl); hi = up(up(hi * whi) + ch)
    return lo, hi


# ------------------------------------------------------------------ exp
EXP_XMIN, EXP_XMAX = -700.0, 709.0


def exp_b(x):
    """(lo, hi) with lo <= exp(x) <= hi, x a float array."""
    x = np.asarray(x, float)
    xc = np.clip(x, EXP_XMIN, EXP_XMAX)
    k = np.rint(xc * INV_LN2)
    assert np.all(np.abs(k) <= 2 ** 20)
    t = xc - k * L2A                           # k * L2A exact (<= 21 + 32 bits)
    tlo, thi = dn(t), up(t)
    p1 = k * L2B_LO; p2 = k * L2B_HI
    kblo = dn(np.minimum(p1, p2)); kbhi = up(np.maximum(p1, p2))
    rlo = dn(tlo - kbhi); rhi = up(thi - kblo)
    assert np.all(np.abs(rlo) <= 0.36) and np.all(np.abs(rhi) <= 0.36), 'exp: argument reduction'
    plo, _ = _horner_point(EXP_C, rlo)
    _, phi = _horner_point(EXP_C, rhi)
    vlo = dn(plo - EXP_REM); vhi = up(phi + EXP_REM)
    ki = k.astype(np.int64)
    lo = np.ldexp(vlo, ki); hi = np.ldexp(vhi, ki)
    lo = np.where(x < EXP_XMIN, 0.0, lo)
    hi = np.where(x > EXP_XMAX, PINF, hi)
    return lo, hi


# ------------------------------------------------------------------ 2 atanh(u) for a point u, |u| <= UMAX
def _atanh2_point(u):
    """enclosure of 2 atanh(u) for a float array u (exact points)."""
    assert np.all(np.abs(u) <= float(UMAX)), 'atanh: |u| too large'
    w = u * u
    wlo = np.maximum(dn(w), 0.0); whi = up(w)
    Plo, Phi = _horner_pos(AT_C, wlo, whi)
    Phi = up(Phi + AT_REM)
    u2 = 2.0 * u                               # exact
    pos = u >= 0
    lo = dn(np.where(pos, u2 * Plo, u2 * Phi))
    hi = up(np.where(pos, u2 * Phi, u2 * Plo))
    return lo, hi


def _udiv(num, dlo, dhi):
    """enclosure of num / d, num an exact float array, d in [dlo, dhi], dlo > 0."""
    pos = num >= 0
    ulo = dn(np.where(pos, num / dhi, num / dlo))
    uhi = up(np.where(pos, num / dlo, num / dhi))
    return ulo, uhi


# ------------------------------------------------------------------ log
def log_b(x):
    """(lo, hi) with lo <= log(x) <= hi, x > 0 a float array (lo = -inf where x == 0)."""
    x = np.asarray(x, float)
    zero = x <= 0
    assert np.all(x >= 0) and np.all(np.isfinite(x))
    xs = np.where(zero, 1.0, x)
    m, e = np.frexp(xs)
    sel = m < SQRT_HALF
    m = np.where(sel, 2.0 * m, m); e = np.where(sel, e - 1, e).astype(float)
    num = m - 1.0                               # exact (Sterbenz, m in [1/2, 2])
    s = m + 1.0
    ulo, _ = _udiv(num, dn(s), up(s))
    _, uhi = _udiv(num, dn(s), up(s))
    Flo, _ = _atanh2_point(ulo)
    _, Fhi = _atanh2_point(uhi)
    pe = e >= 0
    a1 = e * L2LO; a2 = e * L2HI
    elo = np.where(e == 0, 0.0, dn(np.where(pe, a1, a2)))
    ehi = np.where(e == 0, 0.0, up(np.where(pe, a2, a1)))
    lo = dn(elo + Flo); hi = up(ehi + Fhi)
    lo = np.where(zero, NINF, lo); hi = np.where(zero, NINF, hi)
    return lo, hi


# ------------------------------------------------------------------ log1p
def log1p_b(t):
    """(lo, hi) with lo <= log(1+t) <= hi, t > -1 a float array."""
    t = np.asarray(t, float)
    assert np.all(t > -1) and np.all(np.isfinite(t))
    small = (t >= -0.25) & (t <= 0.375)
    ts = np.where(small, t, 0.0)
    s = 2.0 + ts
    ulo, _ = _udiv(ts, dn(s), up(s))
    _, uhi = _udiv(ts, dn(s), up(s))
    Slo, _ = _atanh2_point(ulo)
    _, Shi = _atanh2_point(uhi)
    tl = np.where(small, 1.0, t)
    v = 1.0 + tl
    vlo = np.where(small, 1.0, dn(v)); vhi = np.where(small, 1.0, up(v))
    assert np.all(vlo > 0)
    Llo, _ = log_b(vlo)
    _, Lhi = log_b(vhi)
    return np.where(small, Slo, Llo), np.where(small, Shi, Lhi)


# ------------------------------------------------------------------ expm1
def expm1_b(x):
    """(lo, hi) with lo <= exp(x) - 1 <= hi, x a float array."""
    x = np.asarray(x, float)
    small = np.abs(x) <= 0.36
    xs = np.where(small, x, 0.0)
    Qlo, Qhi = _horner_point(EM1_C, xs)
    Qlo = dn(Qlo - EM1_REM); Qhi = up(Qhi + EM1_REM)
    pos = xs >= 0
    slo = dn(np.where(pos, xs * Qlo, xs * Qhi)); shi = up(np.where(pos, xs * Qhi, xs * Qlo))
    Elo, Ehi = exp_b(np.where(small, 0.0, x))
    llo = dn(Elo - 1.0); lhi = up(Ehi - 1.0)
    return np.where(small, slo, llo), np.where(small, shi, lhi)


# ------------------------------------------------------------------ one-sided helpers on (bounds of) arguments
def exp_lo(x): return exp_b(x)[0]
def exp_hi(x): return exp_b(x)[1]
def log_lo(x): return log_b(x)[0]
def log_hi(x): return log_b(x)[1]
def log1p_lo(x): return log1p_b(x)[0]
def log1p_hi(x): return log1p_b(x)[1]
def expm1_lo(x): return expm1_b(x)[0]
def expm1_hi(x): return expm1_b(x)[1]


def pow_up(x, k):
    """upper bound of x**k for x >= 0 and a positive integer k (repeated outward multiplication)."""
    x = np.asarray(x, float); r = x
    for _ in range(k - 1):
        r = up(r * x)
    return r


def pow_dn(x, k):
    x = np.asarray(x, float); r = x
    for _ in range(k - 1):
        r = np.maximum(dn(r * x), 0.0)
    return r


# ------------------------------------------------------------------ self-test (bug check against mpmath)
if __name__ == '__main__':
    import sys, os, time
    import mpmath as mp
    mp.mp.dps = 50
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    rng = np.random.default_rng(12345)
    LOG = []
    def pr(*a):
        s = ' '.join(str(v) for v in a); print(s, flush=True); LOG.append(s)
    t0 = time.time()
    pr('l4_rig self-test: %d log-uniform samples per range + edge points; check lo <= f(x) <= hi in 50-digit mpmath'
       % N)
    pr('  ln2 in [%r, %r]; L2A = %r (32 bits); remainders exp %.2e, expm1 %.2e, atanh %.2e'
       % (L2LO, L2HI, L2A, EXP_REM, EM1_REM, AT_REM))
    def lu(a, b, n, sign=1.0):
        return sign * np.exp(rng.uniform(np.log(a), np.log(b), n))
    edge = np.array([0.0, 1e-300, 5e-324, 1e-16, 0.36, 0.3600000000000001, 0.25, 0.375, 1.0, 2.0, 0.5,
                     0.7071067811865475, 0.7071067811865476, 1.4142135623730951, 699.0, 700.0, 708.9])
    tests = [
        ('exp', exp_b, mp.exp, [lu(1e-300, 700, N, -1), lu(1e-300, 709, N), edge, -edge]),
        ('log', log_b, mp.log, [lu(1e-308, 1e308, N), lu(0.5, 2.0, N), 1 + lu(1e-16, 1e-3, N, -1),
                                1 + lu(1e-16, 1e-3, N), edge[edge > 0]]),
        ('log1p', log1p_b, mp.log1p, [lu(1e-300, 1e13, N), lu(1e-300, 1 - 1e-16, N, -1), edge,
                                      -edge[(edge > 0) & (edge < 1)]]),
        ('expm1', expm1_b, mp.expm1, [lu(1e-300, 700, N, -1), lu(1e-300, 709, N), edge, -edge]),
    ]
    allok = True
    for name, fn, ref, sets in tests:
        x = np.concatenate(sets)
        lo, hi = fn(x)
        bad = 0; wmax = 0.0; warg = None
        for xi, l, h in zip(x, lo, hi):
            v = ref(mp.mpf(float(xi)))
            if not (mp.mpf(float(l)) <= v <= mp.mpf(float(h))):
                bad += 1
            if v != 0 and np.isfinite(h):
                ul = float(abs(np.spacing(float(v))))
                w = (h - l) / ul if ul > 0 else 0.0
                if w > wmax:
                    wmax, warg = w, float(xi)
        allok = allok and bad == 0
        pr('  %-6s %7d points: violations %d ; max width %.1f ulp (at x = %.6g)' % (name, x.size, bad, wmax, warg))
    pr('  verdict: %s (the proof is the construction; this run only checks the implementation)'
       % ('all enclosures contain the 50-digit value' if allok else 'FAILURE'))
    pr('total %.1fs' % (time.time() - t0))
    open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'l4_rig.out'), 'w').write('\n'.join(LOG) + '\n')
