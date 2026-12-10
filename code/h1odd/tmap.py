"""Float evaluation of the CONTINUOUS map T at a piecewise-linear u=(Pi,X) on given nodes, at given priors p.
Reuses the stage solver of code/h1odd/cont.py (copied here unchanged): uninformed part (Pi_u, X_u) = forward(Stage).
Certain part as in r13_disc.Disc.F:  Pic = b Pbar + k (Xbar + sg Pbar + p),  Xc = Xbar + sg Pbar + p,
with Pbar(p), Xbar(p) the exact means of the piecewise-linear Pi, X over [rho(p-1), rho(p+1)].
T = q (Pic, Xc) + (1-q) (Pi_u, X_u).   (rho=1/2, f=0.1, q exact as in cont.py; Pbar = 1.)"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import cont
from cont import rho, beta, kap, sig, q

def wmean(p, ynodes, vals):
    S = cont.Stage.__new__(cont.Stage)
    e_in = ynodes/rho - p; e_in = e_in[(e_in > -1) & (e_in < 1)]
    E = np.concatenate([[-1.0], e_in, [1.0]]); Fv = np.interp(rho*(p+E), ynodes, vals)
    return 0.5*float((0.5*(Fv[1:]+Fv[:-1])*np.diff(E)).sum())

def T_at(args):
    p, ynodes, Pi, X, n = args
    S = cont.Stage(p, ynodes, Pi); Pu, Xu = cont.forward(S, n)
    Pb = wmean(p, ynodes, Pi); Xb = wmean(p, ynodes, X)
    Xc = Xb + sig*Pb + p; Pc = beta*Pb + kap*Xc
    return q*Pc + (1-q)*Pu, q*Xc + (1-q)*Xu, S.kind

def T(ps, ynodes, Pi, X, pool=None, n=6000):
    a = [(float(p), ynodes, Pi, X, n) for p in ps]
    r = pool.map(T_at, a) if pool is not None else list(map(T_at, a))
    return np.array([x[0] for x in r]), np.array([x[1] for x in r]), ''.join(x[2][0] for x in r)

def uN_odd():
    """u_N of Theorem H: the 32/40 certified centre made exactly odd (as code/h1odd/s6_make_xodd.py does)."""
    x = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'r13_x_32_40.npy')); n = 32; h = n//2; y = x.copy()
    for c in (0, n):
        for j in range(h, n): y[c+n-1-j] = -x[c+j]
    return np.linspace(-1, 1, n), y[:n].copy(), y[n:].copy()
