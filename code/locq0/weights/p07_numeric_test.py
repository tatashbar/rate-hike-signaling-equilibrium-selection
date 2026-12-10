# Problem 7: numerical test of the bound |S(phi)| <= (beta*lam0(a) + sigma(eps)) ||phi|| for a != 1.
# S(phi) = -kappa E[lambda Delta] with the c_+ share lambda of the stage game at q = 0, computed model.
# Run: python -I p07_numeric_test.py > p07_numeric_test.out
import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.optimize import brentq

beta, kappa = 0.99, 0.1
b = beta / kappa
s = 0.5

def make(phi, dphi, a):
    def W(m):
        lo, hi = max(-1.0, m - 1.0), min(1.0, m + 1.0)
        if hi - lo < 1e-12: return phi(lo)
        return quad(phi, lo, hi, epsabs=1e-13, epsrel=1e-13)[0] / (hi - lo)
    def Wp(m):
        lo, hi = max(-1.0, m - 1.0), min(1.0, m + 1.0)
        w = hi - lo
        if w < 1e-9: return 0.5 * dphi(lo)
        if m >= 0:   # window [m-1, 1]: d/dm = (W - phi(m-1))/(2-m)
            return (W(m) - phi(m - 1.0)) / w
        return (phi(m + 1.0) - W(m)) / w
    Delta = lambda m: (1 - s) * m - b * W(m)
    Dl = lambda m: s + b * Wp(m)
    Phi = lambda lam, D: a * D * (1 - lam) / ((1 + a) * lam - a) - lam * (1 - D)
    def lam_star(D):
        return (a * (1 - 2 * D) + np.sqrt(a * a * (1 - 2 * D) ** 2 + 4 * a * D * (1 + a) * (1 - D))) / (2 * (1 + a) * (1 - D))
    m0 = brentq(Delta, -1.9, 1.9, xtol=1e-15)
    x0 = 1e-6
    f = lambda m, l: [Phi(l[0], Dl(m)) / Delta(m)]
    gr = np.linspace(m0 + x0, 2.0, 4001); gl = np.linspace(m0 - x0, -2.0, 4001)
    sr = solve_ivp(f, (gr[0], 2.0), [lam_star(Dl(m0 + x0))], t_eval=gr, rtol=1e-10, atol=1e-12, method="LSODA")
    sl = solve_ivp(f, (gl[0], -2.0), [lam_star(Dl(m0 - x0))], t_eval=gl, rtol=1e-10, atol=1e-12, method="LSODA")
    dens = lambda m: (2 - np.abs(m)) / 4
    Dr = np.array([Delta(m) for m in gr]); Dll = np.array([Delta(m) for m in gl])
    I = np.trapezoid(sr.y[0] * Dr * dens(gr), gr) - np.trapezoid(sl.y[0] * Dll * dens(gl), gl)
    lam_all = np.concatenate([sr.y[0], sl.y[0]])
    return -kappa * I, m0, lam_all.min(), lam_all.max()

tests = {
    "constant":       (lambda e: 1.0,                 lambda e: 0.0),
    "sin(e+0.3)":     (lambda e: np.sin(e + 0.3),     lambda e: np.cos(e + 0.3)),
    "1-|e|":          (lambda e: 1.0 - abs(e),        lambda e: -np.sign(e)),
    "e":              (lambda e: e,                   lambda e: 1.0),
    "-cos(e)":        (lambda e: -np.cos(e),          lambda e: np.sin(e)),
    "|e|-0.5":        (lambda e: abs(e) - 0.5,        lambda e: np.sign(e)),
}
# radius eps(a) and factor from p07_sens_constants_a.out
cases = [(0.5, 1.5848932e-3, 0.97494534), (4.0, 3.1622777e-4, 0.9987783), (10.0, 1.4125375e-4, 0.99721897), (18.0, 8.9125094e-5, 0.99779182)]
for a, eps, factor in cases:
    lam0 = np.sqrt(a / (1 + a))
    print("a=%g eps=%.4e: beta*lam0=%.6f, proved factor=%.6f" % (a, eps, beta * lam0, factor))
    for name, (g, dg) in tests.items():
        sup = max(abs(g(e)) for e in np.linspace(-1, 1, 2001))
        phi = lambda e, g=g: eps * g(e) / max(sup, 1.0)
        dphi = lambda e, dg=dg: eps * dg(e) / max(sup, 1.0)
        nrm = eps * sup / max(sup, 1.0)
        S, m0, lmin, lmax = make(phi, dphi, a)
        print("   phi = eps*%-11s m0=%+.5f lambda in [%.5f, %.5f]  S/||phi|| = %+.6f  (bound %.6f)%s"
              % (name, m0, lmin, lmax, S / nrm, factor, "" if abs(S / nrm) <= factor else "  VIOLATION"))
