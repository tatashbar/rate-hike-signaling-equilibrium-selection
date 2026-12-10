"""(H6) at u = u_N + (0, v_X): an exact (up to rounding) LOWER bound on TV(T(u)_Pi') for X-only perturbations.
T is affine in X and X enters only the certain part:  T(u)_Pi = T(u_N)_Pi + q kappa Xbar_v,  Xbar_v(p) = window mean of v_X, so
      T(u)_Pi' = T(u_N)_Pi' + q kappa Xbar_v',   Xbar_v'(p) = [v_X(rho(p+1)) - v_X(rho(p-1))]/2   (exact),
and  TV(T(u)_Pi') >= q kappa TV(Xbar_v') - TV(T(u_N)_Pi')   (TV(T(u_N)_Pi') = 2.2e-5, h6_probe / h56_probe).
Xbar_v' is PL in p with breakpoints where rho(p+-1) meets a node of v_X, so TV(Xbar_v') is computed exactly from its values
at those breakpoints. U puts no bound on TV(v_X'), so v_X can be a sawtooth with slope up to s_X = 0.5 and any amplitude
up to r/w = 2.4e-3: every probe below is in U (checked), and ||v||_w = amplitude/4.
'resonant' = period L = 1/(k+1/2), so that v_X'(rho(p+1)) = -v_X'(rho(p-1)) for all p.  Usage: python3 -I h6_xsaw.py"""
import sys, os, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, hyplib as H
from hyplib import q, kap, rho, W, R_U, S_X, UPS
y32, P32, X32 = H.uN()
def saw(A, L):
    """odd triangle wave on [-1,1]: 0 at 0, peaks +-A, period L, slope 4A/L."""
    k = np.arange(0, int(np.floor(1/(L/4)))+2)*(L/4); vals = A*np.sin(np.pi/2*np.arange(len(k)))
    yv = k[k < 1]; v = vals[k < 1]; v1 = np.interp(1.0, k, vals)
    yv = np.r_[yv, 1.0]; v = np.r_[v, v1]
    return np.r_[-yv[:0:-1], yv], np.r_[-v[:0:-1], v]
def tv_xbar_prime(yv, v):
    br = np.unique(np.clip(np.r_[2*yv-1, 2*yv+1, -1, 1], -1, 1))
    g = 0.5*(np.interp(rho*(br+1), yv, v)-np.interp(rho*(br-1), yv, v)); return float(np.abs(np.diff(g)).sum())
if __name__ == '__main__':
    TV_TuN = 2.1954e-5; out = []
    cases = []
    for A in (R_U/W, 1e-3, 1e-4, 1e-5):
        L0 = 4*A/S_X
        kres = int(np.floor(1/L0-0.5)); Lres = 1/(kres+0.5)      # resonant period >= L0, slope 4A/Lres <= s_X
        cases += [('slope s_X, period 4A/s_X', A, L0), ('resonant period 1/(k+1/2)', A, Lres)]
    for name, A, L in cases:
        yv, v = saw(A, L); m = H.inU(np.array([-1., 1.]), np.zeros(2), yv, v, y32, P32, tol=1e-9)
        tvx = tv_xbar_prime(yv, v); lb = q*kap*tvx-TV_TuN
        o = dict(case=name, amplitude=A, period=L, slope=4*A/L, n_nodes=len(yv), in_U=m['in_U'], norm_w=m['norm_w'], Lip_vX=m['Lip_vX'],
                 TV_Xbar_v_prime=tvx, TV_T_Pi_prime_lower_bound=lb, ratio_to_Ups=lb/UPS)
        out.append(o); print(json.dumps(o), flush=True)
    print('upper limit of the effect for any v_X with Lip <= s_X: q kappa rho s_X * 2 = %.4e (= %.1f Ups)' % (q*kap*rho*S_X*2, q*kap*rho*S_X*2/UPS))
    json.dump(out, open(os.path.join(H.HERE, 'h6_xsaw.json'), 'w'), indent=1)
