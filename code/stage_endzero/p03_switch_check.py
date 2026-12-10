# Problem 3: numerical test of the end-type extension of Theorem 5 (zero of Delta exactly at lo).
# Non-linear stage game  L(r, mu, z) = (int H dmu - r)^2 + a (z + int G dmu - r)^2  on I = [lo, hi].
# Family indexed by eta: Delta_eta(lo) = -eta.  eta = 0: switch game (zero at the end type);
# eta < 0: anchored (Delta > 0 on I); eta > 0: through-zero (interior zero close to lo).
# Run:  python -I p03_switch_check.py > p03_switch_check.out
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

a = 1.5
lo, hi = -1.0, 1.0
lamF = a / (1 + a)

def G(m):  return 0.3 * m + 0.1 * m * m
def Gp(m): return 0.3 + 0.2 * m
def K(m, eta):  return 0.6 * m + 0.1 * np.sin(2 * m) + K0 + eta      # H - G
def Dl(m): return 0.6 + 0.2 * np.cos(2 * m)                          # in [0.4, 0.8] on I
K0 = lo - (0.6 * lo + 0.1 * np.sin(2 * lo))                          # makes Delta_0(lo) = 0
def H(m, eta):  return G(m) + K(m, eta)
def Hp(m): return Gp(m) + Dl(m)
def Delta(m, eta): return m - K(m, eta)
def rFI(m, eta): return (H(m, eta) + a * (m + G(m))) / (1 + a)

def Phi(lam, D):
    return a * D * (1 - lam) / ((1 + a) * lam - a) - lam * (1 - D)
def lam_star(D):   # root of Psi in (lamF, 1)
    Psi = lambda l: a * D + a * (1 - 2 * D) * l + (1 + a) * (D - 1) * l * l
    return brentq(Psi, lamF, 1.0)
def lam_minus(D):  # the other root of Psi (backfiring curve Gamma_-), below lamF
    Psi = lambda l: a * D + a * (1 - 2 * D) * l + (1 + a) * (D - 1) * l * l
    A, Bq, Cq = (1 + a) * (D - 1), a * (1 - 2 * D), a * D
    r1 = (-Bq + np.sqrt(Bq * Bq - 4 * A * Cq)) / (2 * A)
    r2 = (-Bq - np.sqrt(Bq * Bq - 4 * A * Cq)) / (2 * A)
    return min(r1, r2)

def path_from_zero(m0, eta, grid, lam0):
    """lambda path on grid >= m0 (right side) or <= m0 (left), started at lam0 next to m0."""
    lam = np.empty_like(grid)
    right = grid[grid > m0]
    left = grid[grid < m0][::-1]
    f = lambda m, l: Phi(l, Dl(m)) / Delta(m, eta)
    if right.size:
        x0 = 1e-7
        s = solve_ivp(f, (m0 + x0, right[-1]), [lam0], t_eval=np.maximum(right, m0 + x0),
                      rtol=1e-11, atol=1e-13, method="LSODA")
        lam[grid > m0] = s.y[0]
    if left.size:
        x0 = 1e-7
        s = solve_ivp(f, (m0 - x0, left[-1]), [lam_star(Dl(m0))], t_eval=np.minimum(left, m0 - x0),
                      rtol=1e-11, atol=1e-13, method="LSODA")
        lam[grid < m0] = s.y[0][::-1]
    lam[grid == m0] = lam0
    return lam

def path_anchored(eta, grid):
    """anchored at lo with lambda = lamF: first integrate m as a function of lambda (regular), then lambda(m)."""
    g = lambda l, m: Delta(m[0], eta) * ((1 + a) * l - a) / (
        a * Dl(m[0]) * (1 - l) - l * (1 - Dl(m[0])) * ((1 + a) * l - a))
    dl = 1e-4
    s = solve_ivp(g, (lamF, lamF + dl), [lo], rtol=1e-12, atol=1e-15)
    m1 = s.y[0][-1]
    f = lambda m, l: Phi(l, Dl(m)) / Delta(m, eta)
    te = np.maximum(grid, m1)
    s2 = solve_ivp(f, (m1, hi), [lamF + dl], t_eval=te, rtol=1e-11, atol=1e-13, method="LSODA")
    lam = s2.y[0]
    lam[grid < m1] = lamF + dl * np.sqrt(np.maximum(grid[grid < m1] - lo, 0) / (m1 - lo))
    return lam

def play(eta, grid, minus=False):
    if eta < 0:
        lam = path_anchored(eta, grid)
    else:
        m0 = lo if eta == 0 else brentq(lambda m: Delta(m, eta), lo, hi)
        lam0 = lam_minus(Dl(m0)) if minus else lam_star(Dl(m0))
        lam = path_from_zero(m0, eta, grid, lam0)
    r = H(grid, eta) + lam * Delta(grid, eta)
    return lam, r

N = 4001
grid = np.linspace(lo, hi, N)
print("a =", a, " I = [%g, %g]" % (lo, hi), " Dl in [%.3f, %.3f]" % (Dl(grid).min(), Dl(grid).max()),
      " min G' = %.3f" % Gp(grid).min())
print("Delta_0(lo) = %.3e, Delta_0(hi) = %.4f" % (Delta(lo, 0.0), Delta(hi, 0.0)))

# ---- 1. the candidate play at the switch game ----
lam, r = play(0.0, grid)
print("\n[1] switch game, Gamma_+ :")
print("  lambda range on (lo, hi]: [%.6f, %.6f]  (band is (%.6f, 1)); lambda*(Dl(lo)) = %.6f"
      % (lam[1:].min(), lam[1:].max(), lamF, lam_star(Dl(lo))))
dr = np.gradient(r, grid)
print("  min r' = %.5f, min (r' - H') on grid = %.5f  (>0: no backfire)" % (dr.min(), (dr - Hp(grid)).min()))
print("  r(lo) - H(lo) = %.2e;  r(hi) - rFI(hi) = %.5f (>0)" % (r[0] - H(lo, 0.0), r[-1] - rFI(hi, 0.0)))
# slope at lo against c_+ (larger root of n0)
Hl, Gl = Hp(lo), Gp(lo); q0 = 1 + Gl
cc = np.roots([(1 + a), -(2 * Hl + a * (2 * q0 - 1)), Hl * Hl + a * Gl * q0])
print("  c_- , c_+ = %.6f, %.6f ; H'(lo) = %.6f ; slope of play at lo (finite difference) = %.6f"
      % (cc.min(), cc.max(), Hl, (r[4] - r[0]) / (grid[4] - grid[0])))

def loss(rr, hbar, gbar, z):
    return (hbar - rr) ** 2 + a * (z + gbar - rr) ** 2

U = loss(r, H(grid, 0.0), G(grid), grid)

# ---- 2. global IC (brute force) ----
zz = grid[::20]
worst = 0.0
for z in zz:
    Lz = loss(r, H(grid, 0.0), G(grid), z)
    worst = max(worst, loss(np.interp(z, grid, r), H(z, 0.0), G(z), z) - Lz.min())
print("\n[2] global IC: max over types of (own loss - best mimic loss) = %.3e (should be ~0)" % worst)

# ---- 3. off-path rates: D1 belief and deterrence ----
def offpath(r_prof, U_prof, eta, label):
    # beliefs: point masses and two-point mixtures on a grid of types
    mb = np.linspace(lo, hi, 81)
    Hb, Gb = H(mb, eta), G(mb)
    w = np.linspace(0, 1, 11)
    hbar = (w[:, None, None] * Hb[None, :, None] + (1 - w[:, None, None]) * Hb[None, None, :]).ravel()
    gbar = (w[:, None, None] * Gb[None, :, None] + (1 - w[:, None, None]) * Gb[None, None, :]).ravel()
    zt = grid[::40]; Ut = U_prof[::40]
    res = {}
    for side, r_end, end_idx in (("below", r_prof[0], 0), ("above", r_prof[-1], -1)):
        viol_d1 = 0; gain_end = -np.inf; gain_any = -np.inf
        span = 1.0
        for d in np.concatenate([np.logspace(-6, 0, 25) * span]):
            rr = r_end - d if side == "below" else r_end + d
            gains = Ut[:, None] - loss(rr, hbar[None, :], gbar[None, :], zt[:, None])   # types x beliefs
            ge = gains[end_idx]
            # D1: wherever some other type weakly gains, the end type must strictly gain
            others = np.delete(gains, end_idx % len(zt), axis=0)
            bad = (others >= 0) & ~(ge[None, :] > 0)
            viol_d1 += int(bad.any())
            # dominance used in the proof: end type gains most under every belief
            viol_d1 += int((others > ge[None, :] + 1e-12).any())
            # deterrence under the D1 belief (point mass on the end type)
            zend = lo if side == "below" else hi
            gdet = Ut - loss(rr, H(zend, eta), G(zend), zt)
            gain_end = max(gain_end, gdet[end_idx]); gain_any = max(gain_any, gdet.max())
        res[side] = (viol_d1, gain_end, gain_any)
        print("  %s %s the range: D1/dominance violations = %d; max gain of end type under end belief = %.3e;"
              " max gain of any type = %.3e" % (label, side, viol_d1, gain_end, gain_any))
    return res

print("\n[3] off-path rates, switch game, Gamma_+ (gains must be <= 0, violations 0):")
offpath(r, U, 0.0, "Gamma_+")

# ---- 4. limits from both sides ----
print("\n[4] sup-distance between the D1 play of the eta-game and Gamma_+ of the switch game:")
for eta in (-1e-1, -1e-2, -1e-3, -1e-4, -1e-5, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1):
    lam_e, r_e = play(eta, grid)
    kind = "anchored" if eta < 0 else "through-zero"
    print("  eta = %+.0e (%s): sup|r_eta - r_0| = %.3e ; sup|H_eta - H_0| = %.1e"
          % (eta, kind, np.abs(r_e - r).max(), abs(eta)))

# ---- 5. the other candidates fail ----
print("\n[5] other continuous increasing candidates at the switch game:")
lam_m, r_m = play(0.0, grid, minus=True)
print("  Gamma_-: lambda range [%.4f, %.4f]; increasing: %s; r(hi) - rFI(hi) = %.5f (<0: top type gains at a higher rate with belief hi)"
      % (lam_m[1:].min(), lam_m[1:].max(), bool((np.diff(r_m) > 0).all()), r_m[-1] - rFI(hi, 0.0)))
U_m = loss(r_m, H(grid, 0.0), G(grid), grid)
rr = min(rFI(hi, 0.0), r_m[-1] + 0.05)
print("     gain of type hi at rate %.4f under belief hi: %.5f (>0)" % (rr, U_m[-1] - loss(rr, H(hi, 0.0), G(hi), hi)))
# starts above / below the singular point: integrate local IC  r' = psi/phi
def ode_r(m, rr):
    P = H(m, 0.0) - rr[0]; Q = m + G(m) - rr[0]
    return [(Hp(m) * P + a * Gp(m) * Q) / (P + a * Q)]
for eps in (0.05, 0.01, -0.01, -0.05):
    s = solve_ivp(ode_r, (lo, hi), [H(lo, 0.0) + eps], t_eval=grid, rtol=1e-10, atol=1e-12)
    rc = s.y[0]
    if eps > 0:
        print("  start at H(lo)%+.2f: r(lo) - rFI(lo) = %+.4f > 0, so type lo gains at a lower rate with belief lo: gain at rFI(lo) = %.5f"
              % (eps, rc[0] - rFI(lo, 0.0), loss(rc[0], H(lo, 0.0), G(lo), lo) - loss(rFI(lo, 0.0), H(lo, 0.0), G(lo), lo)))
    else:
        print("  start at H(lo)%+.2f: max(r - H) on I = %+.5f (<0), r(hi) - rFI(hi) = %+.5f (<0): fails at the top"
              % (eps, (rc - H(grid, 0.0)).max(), rc[-1] - rFI(hi, 0.0)))
