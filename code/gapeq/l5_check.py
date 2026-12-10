"""l5_check: float bug-check [Numerical] of the pointwise claims of Lemma L (CLOSE45.md) on explicit anchored paths.

For constant fields Dl = D in {D-, D+} (A = A0 + (1 - D) y), anchor values A0 in {1e-12, 1e-16, 1e-20}, and the
directions H1 = H2 = H with H = -a + b y (|H| <= a, H' = b on the layer), we integrate lambda, mu, mu12 on (0, Y]
(log time, Radau, rtol 1e-11) and report the worst ratios
    x^2 / (K_x c+ y / u),   (|mu|/x) / (rho_x M / (kappa u)),   (|mu12|/x) / (R12 / u^2),   u = A0 + c+ y,
which Lemma L asserts to be >= 1, <= 1, <= 1 respectively.  Not part of the certificate.  Writes l5_check.out.
"""
import os, sys
import numpy as np
from scipy.integrate import solve_ivp
from fractions import Fraction as Fr
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import mpmath as mp
from l4_b3_core import Ball
import l5_sliver as S

LOG = []
def pr(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); LOG.append(s)

B = Ball('0.4', Fr(1, 250000))
a, b = B.a, B.b
Y = 1e-6
LC = S.layer_constants(B, a, b, Y, 1e-12)
fl = lambda x: float(mp.mpf(x.a))
Kx = LC['checks']['Kx']; rho = LC['checks']['rho']; kap = LC['checks']['kap']
M = S.UB(LC['M']); R12 = S.UB(LC['R12']); cp = B.cp
pr('l5_check: Lemma L pointwise claims, Y = %g, a = %g, b = %g; K_x = %.6f, rho_x = %.8f, M <= %.6g, R12 <= %.6g'
   % (Y, a, b, Kx, rho, M, R12))
worst = [np.inf, 0.0, 0.0]
for D in (B.Dm, B.Dp):
    sq = np.sqrt(1 + 4 * D - 4 * D * D); R = ((1 - 2 * D) + sq) / (4 * (1 - D)); r2 = ((1 - 2 * D) - sq) / (4 * (1 - D))
    for A0 in (1e-12, 1e-16, 1e-20):
        c = 1 - D
        # tau = ln(1 + c y / A0) (= sigma for constant D); nu = A mu, w = A^2 mu12 (both O(1))
        def rhs(t, z):
            lam, nu, w = z
            x = 2 * lam - 1; A = A0 * np.exp(t); y = (A - A0) / c; H = -a + b * y; dDl = -b
            PhiD = lam + (1 - lam) / x; Phi = D * PhiD - lam
            Pl = -D / x ** 2 - (1 - D); Pll = 4 * D / x ** 3; PlD = 1 - 1 / x ** 2
            dlam = Phi / c
            dnu = (-D * nu / x ** 2 + A * PhiD * dDl - Phi * H) / c
            # d(A^2 mu12)/dtau = [(2c + Phi_l) w + A^3 s12] / c,
            # A^3 s12 = Pll nu^2 + 2 PlD nu dDl A - 2 (Pl nu + PhiD dDl A) H + 2 Phi H^2
            A3s12 = Pll * nu * nu + 2 * PlD * nu * dDl * A - 2 * (Pl * nu + PhiD * dDl * A) * H + 2 * Phi * H * H
            dw = ((2 * c + Pl) * w + A3s12) / c
            return [dlam, dnu, dw]
        t0 = 1e-12; tend = np.log1p(c * Y / A0)
        x0 = np.sqrt(8 * (R - 0.5) * (0.5 - r2) * t0)
        sol = solve_ivp(rhs, [t0, tend], [0.5 + x0 / 2, 0.0, 0.0], method='LSODA', rtol=1e-10, atol=1e-14,
                        dense_output=True)
        assert sol.success, sol.message
        ts = np.concatenate([np.geomspace(1e-9, 1.0, 2000), np.linspace(1.0, tend, 4000)])
        lam, nu, w = sol.sol(ts); A = A0 * np.exp(ts); y = (A - A0) / c; x = 2 * lam - 1; u = A0 + cp * y
        mu = nu / A; m12 = w / (A * A)
        r0 = np.min(x * x / (Kx * cp * y / u))
        r1 = np.max((np.abs(mu) / x) / (rho * M / (kap * u)))
        r2_ = np.max((np.abs(m12) / x) / (R12 / u ** 2))
        worst = [min(worst[0], r0), max(worst[1], r1), max(worst[2], r2_)]
        pr('  D = %.10f A0 = %.0e: min x^2/(K c+ y/u) = %.4f ; max |mu|/x / bound = %.4f ; max |mu12|/x / bound = %.3e'
           % (D, A0, r0, r1, r2_))
pr('  worst: %.4f (>= 1 claimed), %.4f (<= 1), %.3e (<= 1)  -> %s' %
   (worst[0], worst[1], worst[2], 'consistent' if worst[0] >= 1 and worst[1] <= 1 and worst[2] <= 1 else 'VIOLATION'))
open(os.path.join(HERE, 'l5_check.out'), 'w').write('\n'.join(LOG) + '\n')
