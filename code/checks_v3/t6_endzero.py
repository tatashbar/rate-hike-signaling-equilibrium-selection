# A second example for part (e) of thm:N (zero of Delta at the end type lo).
# The example (not that of stage_endzero/): a = 0.7, I = [-1, 1.5],
# G = 0.2 m + 0.06 m^2, D_l = 0.45 + 0.25 cos(1.3 m) in [0.2, 0.7], H = G + int D_l + const, Delta(lo) = -eta.
import math
import numpy as np

a = 0.7; lo, hi = -1.0, 1.5

def Gf(m): return 0.2 * m + 0.06 * m * m
def Gp(m): return 0.2 + 0.12 * m
def Dl(m): return 0.45 + 0.25 * np.cos(1.3 * m)
def IDl(m): return 0.45 * m + (0.25 / 1.3) * np.sin(1.3 * m)

class Game:
    def __init__(self, eta):
        # Delta(m) = m + G - H = m - IDl(m) - const ; Delta(lo) = -eta
        self.const = lo - IDl(lo) + eta
    def H(self, m): return Gf(m) + IDl(m) + self.const
    def Hp(self, m): return Gp(m) + Dl(m)
    def Delta(self, m): return m + Gf(m) - self.H(m)
    def rFI(self, m): return (self.H(m) + a * (m + Gf(m))) / (1 + a)
    def rgap(self, m): return m + Gf(m)
    def slope(self, m, r):
        P = self.H(m) - r; Q = m + Gf(m) - r
        return (self.Hp(m) * P + a * Gp(m) * Q) / (P + a * Q)
    def loss(self, r, m, z):
        return (self.H(m) - r) ** 2 + a * (z + Gf(m) - r) ** 2

def rk4(f, x0, y0, xs):
    ys = np.empty(len(xs)); ys[0] = y0; y = y0
    for i in range(len(xs) - 1):
        h = xs[i + 1] - xs[i]; x = xs[i]
        k1 = f(x, y); k2 = f(x + h / 2, y + h * k1 / 2); k3 = f(x + h / 2, y + h * k2 / 2); k4 = f(x + h, y + h * k3)
        y = y + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6; ys[i + 1] = y
    return ys

def grid_from(m0, eps, n=60000):
    # log-spaced distances from m0
    return m0 + np.exp(np.linspace(math.log(eps), math.log(hi - m0), n))

def roots_c(g, m0):
    Hp = g.Hp(m0); G1 = Gp(m0); q0 = 1 + G1
    A2 = 1 + a; A1 = -(2 * Hp + a * (2 * q0 - 1)); A0 = Hp * Hp + a * G1 * q0
    d = math.sqrt(A1 * A1 - 4 * A2 * A0)
    return (-A1 - d) / (2 * A2), (-A1 + d) / (2 * A2)

g = Game(0.0)
cm, cp = roots_c(g, lo)
print("Delta(lo) = %.2e; c- = %.5f < H'(lo) = %.5f < c+ = %.5f ; c_FI0 = %.5f" % (g.Delta(lo), cm, g.Hp(lo), cp, (g.Hp(lo) + a * (1 + Gp(lo))) / (1 + a)))
eps = 1e-7
ms = grid_from(lo, eps)
gam_p = rk4(g.slope, ms[0], g.H(lo) + cp * eps, ms)
gam_m = rk4(g.slope, ms[0], g.H(lo) + cm * eps, ms)
band_lo = (gam_p - g.rFI(ms)).min(); band_hi = (g.rgap(ms) - gam_p)[:-1].min()
sl = g.slope(ms, gam_p)
print("Gamma+: min(r - rFI) = %.3e (at the start %.3e), min(rgap - r) = %.3e, min(r' - H') = %.4f, slope at start %.5f" % (band_lo, gam_p[0] - g.rFI(ms[0]), band_hi, (sl - g.Hp(ms)).min(), sl[0]))
print("Gamma-: r(hi) - rFI(hi) = %.4f (negative: fails at the top); max(r - rFI) = %.3e" % (gam_m[-1] - g.rFI(hi), (gam_m - g.rFI(ms)).max()))

# brute-force PBE and D1 test of Gamma+ on a coarser set of types
idx = np.unique(np.concatenate([[0], np.searchsorted(ms, np.linspace(lo + 1e-4, hi, 1500)).clip(0, len(ms) - 1)]))
Z = np.concatenate([[lo], ms[idx]]); Rz = np.concatenate([[g.H(lo)], gam_p[idx]])
U = g.loss(Rz, Z, Z)
ic = (U[:, None] - g.loss(Rz[None, :], Z[None, :], Z[:, None])).max()
print("global IC: best gain from mimicking = %.2e" % ic)
# off-path rates; beliefs = mixtures of two types (enter only through (int H, int G))
mb = np.linspace(lo, hi, 61)
w = np.linspace(0, 1, 11)
HH = (w[:, None, None] * g.H(mb)[None, :, None] + (1 - w[:, None, None]) * g.H(mb)[None, None, :]).ravel()
GG = (w[:, None, None] * Gf(mb)[None, :, None] + (1 - w[:, None, None]) * Gf(mb)[None, None, :]).ravel()
def gains(r):
    return U[:, None] - ((HH[None, :] - r) ** 2 + a * (Z[:, None] + GG[None, :] - r) ** 2)
viol_top = 0; viol_bot = 0; maxgain_top_end = -1e9; maxgain_bot_any = -1e9; top_gain_hi_belief = -1e9; bot_gain_lo_belief = -1e9
for k in range(1, 41):
    r = Rz[-1] + 0.02 * k
    gn = gains(r)
    viol_top += int((gn[:-1].max(axis=0) > gn[-1] + 1e-13).sum())   # some lower type gains more than hi under a belief
    top_gain_hi_belief = max(top_gain_hi_belief, (U - g.loss(r, hi, Z)).max())
    r = Rz[0] - 0.02 * k
    gn = gains(r)
    viol_bot += int((gn[1:].max(axis=0) > gn[0] + 1e-13).sum())
    maxgain_bot_any = max(maxgain_bot_any, gn.max())
    bot_gain_lo_belief = max(bot_gain_lo_belief, (U - g.loss(r, lo, Z)).max())
print("rates above the range: beliefs at which a lower type gains more than hi: %d; best gain of any type under belief hi: %.3e" % (viol_top, top_gain_hi_belief))
print("rates below the range: beliefs at which a higher type gains more than lo: %d; best gain of any type under ANY belief: %.3e; under belief lo: %.3e" % (viol_bot, maxgain_bot_any, bot_gain_lo_belief))

# limit from both sides
print("limit (v): sup distance of the D1 play of the perturbed game from Gamma+")
ref_m = np.linspace(lo + 0.02, hi, 400)
ref = np.interp(ref_m, ms, gam_p)
for eta in (1e-1, 1e-2, 1e-3, 1e-4):
    # anchored side: Delta(lo) = +eta > 0, play starts at (lo, rFI(lo)) with infinite slope; integrate m(r)
    ga = Game(-eta)
    r0 = ga.rFI(lo)
    # leave the anchor by the local expansion m - lo = k (r - r0)^2 : phi m' = psi ... use a tiny explicit step
    P = ga.H(lo) - r0; Q = lo + Gf(lo) - r0; psi = ga.Hp(lo) * P + a * Gp(lo) * Q
    dr = 1e-7; dm = -(1 + a) * dr * dr / (2 * psi)       # from r' = psi/phi, phi = -(1+a)(r - rFI)
    xs = lo + dm + np.exp(np.linspace(math.log(1e-12), math.log(hi - lo - dm), 60000)) - 1e-12
    ya = rk4(ga.slope, xs[0], r0 + dr, xs)
    da = np.abs(np.interp(ref_m, xs, ya) - ref).max()
    # through-zero side: Delta(lo) = -eta < 0, zero m0 slightly inside; right branch from m0 with slope c+
    gt = Game(eta)
    l_, h_ = lo, hi
    for _ in range(100):
        mid = 0.5 * (l_ + h_)
        if gt.Delta(mid) < 0: l_ = mid
        else: h_ = mid
    m0 = 0.5 * (l_ + h_)
    c_m, c_p = roots_c(gt, m0)
    xt = grid_from(m0, 1e-9)
    yt = rk4(gt.slope, xt[0], gt.H(m0) + c_p * 1e-9, xt)
    sel = ref_m > m0 + 1e-6
    dt = np.abs(np.interp(ref_m[sel], xt, yt) - ref[sel]).max()
    print("  eta = %.0e: anchored side %.3e ; through-zero side %.3e (m0 - lo = %.2e)" % (eta, da, dt, m0 - lo))
