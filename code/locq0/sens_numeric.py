# Numerical checks of the proof of Lemma lem:sens (restated one-point form) in the computed model
# (a=1, s=1/2, e,nu ~ U[-1,1], beta=0.99, kappa=0.1).  For test functions phi with ||phi||_inf <= eps and
# Lip(phi) <= eps we solve the non-linear q=0 stage problem (c_+ play, lambda equation), and check:
#  (i)  the exact identities of the proof:  R+ := int_{m0}^2 mu Delta f  =  sqrt2 b int W' E  =  -sqrt2 b int W E',
#  (ii) ||E_phi' - calE'||_{L1} (extended by zero) against the certified bound Xi(eps) of constants.py,
#  (iii) |S(phi)| <= (beta/sqrt2 + varsigma(eps)) ||phi||_inf, and the size of S - S0'[phi],
#  (iv) a probe of the two-point (Lipschitz) form of the original lemma, which the restated lemma does not claim.
# Run: python3 -I numeric_check.py
import sys, os
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

beta, kappa = 0.99, 0.1; b = beta/kappa; s = 0.5
r2 = np.sqrt(2.0); lam0 = 1/r2; gam0 = 2+r2; PhiD = r2; k = 4+2*r2

def Phi(l, D): return D*(1-l)/(2*l-1) - l*(1-D)
def PhiL(l, D): return -D/(2*l-1)**2 - (1-D)
def lstar(D): return (1-2*D+np.sqrt(1+4*D-4*D**2))/(4*(1-D))
f = lambda m: (2-np.abs(m))/4

# canonical functions
alpha = (k-1)*2**(1-k)/((k-2)*(k-3))
calEp = lambda t: alpha*t**(k-2) + 1/(2*(k-2)) - t/(2*(k-3))
v0 = lambda t: 2**(2-k)*t**(k-2)/((k-2)*(k-3)) + 1/(k-2) - t/(2*(k-3))

# Gauss-Legendre nodes on [0,1]
gx, gw = np.polynomial.legendre.leggauss(80); gx = (gx+1)/2; gw = gw/2

class TestPhi:
    """phi given as a sympy expression in e on [-1,1] (piecewise allowed)."""
    def __init__(self, expr, e):
        self.F = sp.lambdify(e, expr, 'numpy')
        self.dF = sp.lambdify(e, sp.diff(expr, e), 'numpy')
        self.I = sp.lambdify(e, sp.integrate(expr, (e, -1, e)), 'numpy')
        self.I1 = float(sp.integrate(expr, (e, -1, 1)))
        ee = np.linspace(-1, 1, 200001)
        vals = np.asarray(self.F(ee), dtype=float)*np.ones_like(ee)
        self.sup = np.max(np.abs(vals)); self.lip = np.max(np.abs(np.diff(vals)/np.diff(ee)))
        self.mean = self.I1/2
    def phi(self, e): return np.asarray(self.F(e), dtype=float)*np.ones_like(np.asarray(e, dtype=float))
    def dphi(self, e): return np.asarray(self.dF(e), dtype=float)*np.ones_like(np.asarray(e, dtype=float))
    def W(self, m):
        m = np.atleast_1d(np.asarray(m, dtype=float)); out = np.empty_like(m)
        p = m >= 0
        mp_ = m[p]; out[p] = (self.I1 - self.I(mp_-1))/(2-mp_) if mp_.size else out[p]
        mn = m[~p]; out[~p] = self.I(mn+1)/(2+mn) if mn.size else out[~p]
        near = np.abs(m) > 2-1e-6
        if near.any():  # quadrature form, safe at the edges
            for i in np.where(near)[0]:
                mm = m[i]
                out[i] = np.sum(gw*self.phi(mm-1+(2-mm)*gx)) if mm >= 0 else np.sum(gw*self.phi(-1+(2+mm)*gx))
        return out
    def Wp(self, m, side=+1):
        """W'(m); at m=0 the one-sided value on the given side."""
        m = np.atleast_1d(np.asarray(m, dtype=float)); out = np.empty_like(m)
        for i, mm in enumerate(m):
            pos = mm > 0 or (mm == 0 and side > 0)
            if pos: out[i] = np.sum(gw*(1-gx)*self.dphi(mm-1+(2-mm)*gx))
            else:   out[i] = np.sum(gw*gx*self.dphi(-1+(2+mm)*gx))
        return out

def Wp_exact(T, m, side=+1):
    # difference-quotient formula away from the edges (exact for piecewise phi), quadrature near the edges
    m = np.atleast_1d(np.asarray(m, dtype=float)); W = T.W(m); out = np.empty_like(m)
    for i, mm in enumerate(m):
        pos = mm > 0 or (mm == 0 and side > 0)
        if abs(mm) < 2-1e-3:
            out[i] = (W[i]-T.phi(mm-1))/(2-mm) if pos else (T.phi(mm+1)-W[i])/(2+mm)
        else:
            out[i] = T.Wp(mm, side)[0]
    return out

def find_m0(T):
    from scipy.optimize import brentq
    Del = lambda m: (1-s)*m - b*T.W(m)[0]
    return brentq(Del, -0.5, 0.5, xtol=1e-15, rtol=1e-15)

def right_side(T, h_rel=1e-13, npts=4001):
    """Solve the right side (m0,2]: lambda equation, then the adjoint v equation, in t=log(m-m0)."""
    m0 = find_m0(T)
    Dl = lambda m, side=+1: s + b*Wp_exact(T, m, side)[0]
    Del = lambda m: (1-s)*m - b*T.W(m)[0]
    t_end = np.log(2-m0); t_start = np.log(h_rel)
    breaks = [t_start]
    if m0 < -1e-11: breaks.append(np.log(-m0))
    breaks.append(t_end)
    # forward: lambda; start at the c_+ value lambda*(D_l(m0+))
    lam_init = lstar(Dl(m0, +1) if m0 != 0 else Dl(0.0, +1))
    sols = []; y0 = [lam_init]
    for a_, b_ in zip(breaks[:-1], breaks[1:]):
        def rhs(t, y):
            x = np.exp(t); m = m0 + x
            side = +1
            return [x*Phi(y[0], Dl(m, side))/Del(m)]
        sol = solve_ivp(rhs, [a_, b_], y0, method='DOP853', rtol=1e-12, atol=1e-14, dense_output=True)
        sols.append((a_, b_, sol)); y0 = [sol.y[0, -1]]
    def lam(t):
        for a_, b_, sol in sols:
            if a_ <= t <= b_:
                assert sol.status == 0, sol.message
                return sol.sol(min(max(t, sol.t[0]), sol.t[-1]))[0]
        raise ValueError
    def gamma(m, l, D):
        mu = l-lam0
        return -PhiL(lam0, D) if abs(mu) < 1e-13 else (Phi(lam0, D)-Phi(l, D))/mu
    # backward: v with v(2)=0;  Delta v' = (gamma - 2 Delta') v - f,  Delta' = 1 - D_l
    vsols = []; y0 = [0.0]
    for a_, b_ in reversed(list(zip(breaks[:-1], breaks[1:]))):
        def rhs(t, y):
            x = np.exp(t); m = m0 + x; D = Dl(m, +1); l = lam(t)
            g = gamma(m, l, D)
            return [x*((g-2*(1-D))*y[0] - f(m))/Del(m)]
        sol = solve_ivp(rhs, [b_, a_], y0, method='DOP853', rtol=1e-12, atol=1e-14, dense_output=True)
        vsols.append((a_, b_, sol)); y0 = [sol.y[0, -1]]
    def vfun(t):
        for a_, b_, sol in vsols:
            if a_ <= t <= b_:
                assert sol.status == 0, sol.message
                return sol.sol(min(max(t, sol.t[-1]), sol.t[0]))[0]
        raise ValueError
    # integrals in t on each piece (Gauss-Legendre composite)
    R_plus = 0.0; IWpE = 0.0; IWEp = 0.0; L1_v_vt = 0.0
    taus, Eps_, vs = [], [], []
    for a_, b_ in zip(breaks[:-1], breaks[1:]):
        edges = np.linspace(a_, b_, 400)
        for ta, tb in zip(edges[:-1], edges[1:]):
            tt = ta + (tb-ta)*gx[::4]; ww = (tb-ta)*gw[::4]*4/np.sum(gw[::4]*4)  # 20-pt rule rescaled
            xx = np.exp(tt); mm = m0 + xx
            ll = np.array([lam(t) for t in tt]); vv = np.array([vfun(t) for t in tt])
            DD = np.array([Dl(m, +1) for m in mm]); dd = np.array([Del(m) for m in mm])
            WW = T.W(mm); WWp = np.array([Wp_exact(T, m, +1)[0] for m in mm])
            gg = np.array([gamma(m, l, D) for m, l, D in zip(mm, ll, DD)])
            EE = dd*vv; EEp = (gg-(1-DD))*vv - f(mm)
            R_plus += np.sum(ww*xx*(ll-lam0)*dd*f(mm))
            IWpE += np.sum(ww*xx*WWp*EE); IWEp += np.sum(ww*xx*WW*EEp)
            taus.append(mm); Eps_.append(EEp); vs.append(vv)
    taus = np.concatenate(taus); Eps_ = np.concatenate(Eps_); vs = np.concatenate(vs)
    return dict(m0=m0, R_plus=R_plus, IWpE=IWpE, IWEp=IWEp, taus=taus, Ep=Eps_, v=vs,
                lam_range=(min(sol.y[0].min() for _, _, sol in sols), max(sol.y[0].max() for _, _, sol in sols)))

def L1_diff_Ep(res):
    """|| E_phi' 1_{tau>m0} - calE' 1_{tau>0} ||_{L1}, by quadrature on a fine merged grid (linear interp in tau)."""
    m0 = res['m0']; tau = res['taus']; Ep = res['Ep']
    o = np.argsort(tau); tau = tau[o]; Ep = Ep[o]
    grid = np.unique(np.concatenate([np.linspace(min(m0, 0), 2, 400001), [0.0, m0]]))
    Ephi = np.where(grid > m0, np.interp(grid, tau, Ep), 0.0)
    gpos = np.clip(grid, 1e-300, None)
    E0 = np.where(grid > 0, calEp(gpos), 0.0)
    d = np.abs(Ephi - E0)
    return np.trapezoid(d, grid)

def S_full(T, Tt):
    rp = right_side(T); rm = right_side(Tt)
    # S = beta*lam0*E[phi] - kappa*(R+(phi) - R+(phi~))
    S = beta*lam0*T.mean - kappa*(rp['R_plus'] - rm['R_plus'])
    return S, rp, rm

def K0(e):
    # canonical kernel lam0/2 + PhiD [J(1+e)+J(1-e)], J by fine quadrature
    tt = np.linspace(0, 2, 200001); jj = calEp(np.clip(tt, 1e-300, None))/(2-np.clip(tt, None, 2-1e-12))
    J = np.concatenate([[0], np.cumsum((jj[1:]+jj[:-1])/2*np.diff(tt))])
    return lam0/2 + PhiD*(np.interp(1+e, tt, J) + np.interp(1-e, tt, J))

import sens_constants as C   # certified bounds (interval arithmetic)

e = sp.Symbol('e', real=True)
def tests(eps):
    E = sp.nsimplify(eps)
    return {
        'eps*(1-|e|)':            E*(1-sp.Abs(e)),
        'eps*(|e-0.3|-0.5)':      E*(sp.Abs(e-sp.Rational(3, 10))-sp.Rational(1, 2)),
        'eps*(sin(3e)/3+0.5)':    E*(sp.sin(3*e)/3+sp.Rational(1, 2)),
        'eps*(e^2-1/3)/2':        E*(e**2-sp.Rational(1, 3))/2,
        '(eps/20)*sin(20e)':      E/20*sp.sin(20*e),
        '-eps*|e+0.6|+0.6eps':    -E*sp.Abs(e+sp.Rational(3, 5))+E*sp.Rational(3, 5),
        'eps*e':                  E*e,
    }

ee = np.linspace(-1, 1, 20001)
K0e = K0(ee)
print(f'canonical kernel: min K0 = {K0e.min():.6f}, int K0 = {np.trapezoid(K0e, ee):.8f} (lam0 = {lam0:.8f})')
for eps in [1e-4, 5e-4, 1e-3]:
    cst = C.constants(C.mp.mpf(eps)); Xi = float(cst['Xi'].b); sig = float(cst['sig'].b)
    print(f'\n=== eps = {eps:g}: certified Xi(eps) = {Xi:.6g}, varsigma(eps) = {sig:.6g}, beta/sqrt2+varsigma = {beta*lam0+sig:.6f}')
    for name, expr in tests(eps).items():
        T = TestPhi(expr, e); Tt = TestPhi(-expr.subs(e, -e), e)
        assert T.sup <= eps*(1+1e-9) and T.lip <= eps*(1+1e-6), (name, T.sup, T.lip)
        S, rp, rm = S_full(T, Tt)
        lin = beta*np.trapezoid(K0e*T.phi(ee), ee)
        idn = max(abs(rp['R_plus']-PhiD*b*rp['IWpE']), abs(rp['IWpE']+rp['IWEp']))/max(abs(rp['R_plus']), 1e-30)
        l1p, l1m = L1_diff_Ep(rp), L1_diff_Ep(rm)
        eta = T.sup
        print(f'{name:22s} eta={eta:.2e} m0={rp["m0"]:+.2e} lam in [{rp["lam_range"][0]:.5f},{rp["lam_range"][1]:.5f}] '
              f'|S|/eta={abs(S)/eta:.5f} bound={beta*lam0+sig:.5f} |S-S0\'|/eta={abs(S-lin)/eta:.2e} (varsigma={sig:.2e}) '
              f'identity relerr={idn:.1e} L1(E\'-calE\') = {l1p:.2e}, {l1m:.2e} <= Xi={Xi:.2e}: {max(l1p, l1m) <= Xi}')

# (iv) probe of the two-point form: phi1 fixed in V_eps, phi2 = phi1 + delta with small delta
print('\n=== probe of the two-point (Lipschitz) form, eps = 1e-3 (not claimed by the restated lemma)')
eps = 1e-3; Es = sp.nsimplify(eps)
base = {'eps*(1-|e|)*0.9': Es*(1-sp.Abs(e))*sp.Rational(9, 10), '0.9eps*(|e-0.3|-0.5)': sp.Rational(9, 10)*Es*(sp.Abs(e-sp.Rational(3, 10))-sp.Rational(1, 2))}
pert = {'+1e-5*cos(2e)/2': sp.Rational(1, 10**5)*sp.cos(2*e)/2, '+1e-5*(e^2-1/3)/2': sp.Rational(1, 10**5)*(e**2-sp.Rational(1, 3))/2,
        '+1e-5*sign-like': sp.Rational(1, 10**5)*(sp.Rational(1, 2)-sp.Abs(e))}
for bn, bexpr in base.items():
    T1 = TestPhi(bexpr, e); S1, _, _ = S_full(T1, TestPhi(-bexpr.subs(e, -e), e))
    for pn, pexpr in pert.items():
        ex2 = bexpr+pexpr; T2 = TestPhi(ex2, e)
        S2, _, _ = S_full(T2, TestPhi(-ex2.subs(e, -e), e))
        Td = TestPhi(pexpr, e)
        print(f'{bn:22s}{pn:20s} |S2-S1|/||delta|| = {abs(S2-S1)/Td.sup:.5f}  (beta/sqrt2 = {beta*lam0:.5f}); '
              f'phi2 in V_eps: sup={T2.sup/eps:.3f}eps lip={T2.lip/eps:.3f}eps')
