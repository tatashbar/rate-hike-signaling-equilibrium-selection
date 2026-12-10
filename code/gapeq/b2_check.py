import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))  # own folder on sys.path (needed under python3 -I)
"""b2_check: floating-point cross-checks of the certified BOUND2 components (NOT a certificate).

    python3 b2_check.py 0.4     (writes b2_check_0.4.out)

For several m0 = 1 + d0 it recomputes, by independent float quadrature,
  T = int k + c0 (must be <= R), the negative mass of k, N2 = int |d_m0 Kcal| (two ways:
  finite differences of the cumulative kernel, and the decomposition of Lemma 3), |dT/dm0|,
and, for through-zero priors, int |R f_z + Phi_D d_w K| on a grid of m0; and the constrained
kernel norm on a grid of p. Each float value must lie below the certified upper bound
printed by b2_cert.py.
"""
import sys, time
import numpy as np
from b2_core import Calib, fhat_float

f = sys.argv[1] if len(sys.argv) > 1 else '0.4'
out = open(__file__.replace('.py', '_%s.out' % f), 'w')
def say(*a):
    s = ' '.join(str(x) for x in a); print(s); out.write(s + '\n'); out.flush()

C = Calib(f)
D = float(C.Dfr); R = float(C.R.mid()); r2 = float(C.r2.mid()); gam = float(C.gam.mid())
PhiDR = float(C.PhiDR.mid()); k = float(C.kfr); d0max = float(C.d0max.mid())
al1 = (2 * R - 1) / (R - r2); al2 = (2 * r2 - 1) / (R - r2)
c2 = 1 / ((2 * R - 1) * (R - r2)); c3 = 1 / ((2 * r2 - 1) * (R - r2)); K2 = D / (2 * (1 - D))
xa = np.geomspace(1e-6, 0.5, 4000); la = 0.5 + xa / 2; ra = R - la
rb = np.geomspace(R - 0.75, 1e-13, 4000)[1:]; lb = R - rb; xb = 2 * lb - 1
xt = np.concatenate([xa, xb]); rt = np.concatenate([ra, rb]); lt = np.concatenate([la, lb])
st = np.concatenate([0.5 * (-al1 * np.log1p(-xa / (2 * R - 1)) + al2 * np.log1p(xa / (1 - 2 * r2))),
                     0.5 * (al1 * np.log((R - 0.5) / rb) + al2 * np.log1p(xb / (1 - 2 * r2)))])
gt = np.log(xt) - K2 * c2 * np.log(rt) + K2 * c3 * np.log(lt - r2)
assert np.all(np.diff(st) > 0)
Gt = np.exp(gt - gt[-1])                        # normalized G
Psi = np.cumsum(np.concatenate([[0.5 * Gt[0] * (lt[0] - 0.5)], 0.5 * (Gt[1:] + Gt[:-1]) * np.diff(lt)]))
lnPhiG = np.log(lt + (1 - lt) / xt) + gt - gt[-1]
Phi = lambda l: D * (1 - l) / (2 * l - 1) - l * (1 - D)


def fields(s):
    l = np.interp(s, st, lt); g = np.interp(s, st, gt - gt[-1]); P = np.interp(s, st, Psi)
    pg = np.interp(s, st, lnPhiG)
    big = s > st[-1]
    l = np.where(big, R - (R - lt[-1]) * np.exp(-gam * (s - st[-1])), l)
    g = np.where(big, (gam - 1) * (s - st[-1]), g)
    pg = np.where(big, np.log(PhiDR) + g, pg)
    P = np.where(big, Psi[-1], P)
    x = 2 * l - 1
    return l, g, P, pg, x, D / ((1 - D) * x * x), l + (1 - l) / x, Phi(l) / (1 - D)


def anchored(d0, ny=2400):
    """float N2 by the decomposition (Lemma 3), signed integral, T, negmass, |dT|."""
    y = np.concatenate([np.geomspace(1e-7 * max(d0, 1e-3), 1e-2, 600), np.linspace(1e-2, 2, ny)[1:]])
    s = np.log1p(y / d0)
    l, g, P, pg, x, a, PhiD, Lp = fields(s)
    fh = fhat_float(y); dy = np.gradient(y); d = d0 + y; ds = -y / (d0 * d)
    U = np.triu(np.ones((y.size, y.size)), 0) > 0
    gi = g[:, None]; gj = g[None, :]
    E = np.where(U, np.exp(np.minimum(gi - gj, 0)), 0)
    H = np.where(U, np.exp(np.minimum(pg[:, None] - gj, 50)) + (P[None, :] - P[:, None]) * np.exp(-gj), 0)
    J = a[None, :] * H - (l * a / D)[:, None] * E
    W = fh[None, :] * dy[None, :]
    dK = ds * np.sum(W * J * U, 1) - np.sum(W * a[None, :] * H * (y[None, :] - y[:, None]) / (d[:, None] * d[None, :]) * U, 1)
    N2 = np.sum(np.abs(dK) * dy)
    # Q(y) = int_y^2 E(y,z) fhat dz ; k = lambda a Q/(D d) - b fhat
    Q = np.sum(W * E * U, 1)
    kk = l * a * Q / (D * d) - (1 - l) / x * fh
    G = lambda z: Lp  # unused
    T = np.sum(fh * (l - np.where(True, (P * np.exp(-g)), 0)) * dy)   # T = int fhat [Lambda - V], V = Psi/G
    neg = np.sum(np.maximum(-kk, 0) * dy)
    sg = np.concatenate([np.geomspace(1e-9, 1e-2, 400), np.linspace(1e-2, 12 * 19.7 / gam, 40000)[1:]])
    l2, g2, P2, pg2, x2, a2, PhiD2, Lp2 = fields(sg)
    yy = d0 * np.expm1(sg); fh2 = np.where(yy <= 2, fhat_float(np.minimum(yy, 2)), 0)
    dT = np.trapezoid(np.expm1(sg) * a2 * P2 * np.exp(-g2) * fh2, sg)
    return N2, np.sum(dK * dy), T, neg, dT


def through_zero(m0, n=20000):
    """float int |R f + Phi_D d_wK| at a through-zero prior m0 in [0, 1)."""
    tot = 0.0; totA = 0.0
    for side in (+1, -1):
        L = 1 - m0 if side > 0 else 1 + m0
        v = np.concatenate([np.geomspace(1e-9, 1e-3, 2000), np.linspace(1e-3, L, n)[1:]])
        v = v[v < L]
        w = m0 + side * v; fw = fhat_float(1 - w)
        # v^{g-2} J(w) = int_w^{edge} f(z) (v/u)^{g-2} du/u, u = |z - m0|, via cumulative sums from the edge
        lu = np.log(v); du = np.gradient(v)
        # A(v) = Phi_D (g-1) sum_{u>v} f(u) exp((g-2)(ln v - ln u)) du / u
        Aint = np.zeros_like(v)
        acc = 0.0; lref = lu[-1]
        terms = fw * du / v
        # backward recursion: S(v_i) = exp((g-2)(ln v_i - ln v_{i+1})) S(v_{i+1}) + term_i
        for i in range(v.size - 1, -1, -1):
            if i < v.size - 1:
                acc = acc * np.exp((gam - 2) * (lu[i] - lu[i + 1]))
            acc += terms[i]
            Aint[i] = acc
        A = PhiDR * (gam - 1) * Aint
        B = (PhiDR - R) * fw
        tot += np.sum(np.minimum(A, B) * du); totA += np.sum(A * du)
    # int|A-B| = int A + int B - 2 int min with the exact int A = Phi_D, int B = c_R (H1 Lemma 3.2);
    # the raw rectangle-rule int A (printed) overestimates Phi_D by O(grid)
    return PhiDR + (PhiDR - R) - 2 * tot, totA


t0 = time.time()
say('BOUND2 float cross-checks (NOT certified), f = %s; R = %.10f, gamma = %.6f, Phi_D/gamma = %.8f'
    % (f, R, gam, PhiDR / gam))
say('\nanchored priors: m0 = 1 + d0')
say('  %-10s %-12s %-12s %-12s %-12s %-12s' % ('d0', 'N2 float', 'signed', 'T float', 'negmass', '|dT|'))
for d0 in [1e-3, 0.01, 0.1, 0.3, 0.6, 1.0, d0max]:
    if d0 > d0max + 1e-12:
        continue
    N2, sg_, T, neg, dT = anchored(d0)
    say('  %-10.5f %-12.8f %-12.8f %-12.8f %-12.2e %-12.3e' % (d0, N2, sg_, T, neg, dT))
for d0 in ([2.0, 5.0, 10.0, 20.0, d0max] if d0max > 2 else []):
    N2, sg_, T, neg, dT = anchored(d0)
    say('  %-10.5f %-12.8f %-12.8f %-12.8f %-12.2e %-12.3e' % (d0, N2, sg_, T, neg, dT))
say('\nthrough-zero priors: int|R f + Phi_D d_wK| (certified bound uses sup over m0)')
vals = [(m0, through_zero(m0)) for m0 in [0.0, 0.25, 0.5, 0.75, 0.9, 0.99, 0.999]]
for m0, (v, vA) in vals:
    say('  m0 = %.3f: %.8f   (quadrature int A = %.6f vs exact Phi_D = %.6f)' % (m0, v, vA, PhiDR))
say('\nconstrained kernel norm int|(1+b+sk) rho f_{rho e}(u) - b rho^2 f_{rho^2 e + rho e\'}(u + p/4)| du')
from math import comb, factorial
def usd(x, n1, h1, n2, h2):
    n = n1 + n2; left = -(n1 * h1 + n2 * h2); v = 0
    for i in range(n1 + 1):
        for j in range(n2 + 1):
            v = v + (-1) ** (i + j) * comb(n1, i) * comb(n2, j) * np.maximum(x - left - 2 * h1 * i - 2 * h2 * j, 0) ** (n - 1)
    return v / (factorial(n - 1) * (2 * h1) ** n1 * (2 * h2) ** n2 if n2 else factorial(n - 1) * (2 * h1) ** n1)
u = np.linspace(-0.9, 0.9, 400001)
for p in [0.0, 0.2, 0.4, 0.6, 0.8]:
    A = 1.045 * usd(u, 4, 0.1, 0, 1.0); B = 0.2475 * usd(u + p / 4, 4, 0.05, 4, 0.1)
    say('  p = %.1f: %.8f' % (p, np.trapezoid(np.abs(A - B), u)))
say('\ntotal time %.1fs' % (time.time() - t0))
