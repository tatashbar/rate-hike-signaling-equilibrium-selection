"""Shared float helpers for the Hypothesis H probes (staging copy; nothing here is an enclosure).
Model: rho=1/2, f=0.1; T = q (Pic, Xc) + (1-q) (Pi_u, X_u), with the stage solver of cont.py (copied unchanged from
code/h1odd) and the certain part of tmap.py:  Pic = b Pbar + k Xc,  Xc = Xbar + sg Pbar + p,
Pbar(p), Xbar(p) = exact means of the PL functions over the window [rho(p-1), rho(p+1)].
The uninformed part (Pi_u, X_u) depends on Pi only; T is affine in X.  Pi and X may have DIFFERENT node sets here.
Exact derivatives of the certain part: Pbar'(p) = [Pi(rho(p+1)) - Pi(rho(p-1))]/2 (same for X).
U = U(r, s, Ups) with r = 6e-4, s = (0.039, 0.5), Ups = 5.86e-4, ||v||_w = max(|v_Pi|, w|v_X|), w = 1/4."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import cont, tmap
from cont import rho, beta, kap, sig, q, bk
W = 0.25; R_U = 6e-4; S_P = 0.039; S_X = 0.5; UPS = 5.86e-4
HERE = os.path.dirname(os.path.abspath(__file__))

def uN(): return tmap.uN_odd()

def wmean(p, yn, vals): return tmap.wmean(p, yn, vals)
def wslope(p, yn, vals): return 0.5*(np.interp(rho*(p+1), yn, vals)-np.interp(rho*(p-1), yn, vals))

def stage(p, yP, Pv):
    """uninformed part (Pi_u, X_u) at p (without the factor 1-q). Not defined for |p| < ~1e-9 (solver), use oddness."""
    S = cont.Stage(float(p), yP, Pv); a, b = cont.forward(S); return float(a), float(b), S.kind

def stage_job(args):
    p, yP, Pv = args
    try: return stage(p, yP, Pv)
    except Exception as e: return (np.nan, np.nan, 'E')

def certain(p, yP, Pv, yX, Xv):
    Pb = wmean(p, yP, Pv); Xb = wmean(p, yX, Xv); Xc = Xb+sig*Pb+p; return beta*Pb+kap*Xc, Xc

def certain_d(p, yP, Pv, yX, Xv):
    Pbp = wslope(p, yP, Pv); Xbp = wslope(p, yX, Xv); Xcp = Xbp+sig*Pbp+1.0; return beta*Pbp+kap*Xcp, Xcp

def stage_many(pool, ps, yP, Pv):
    r = pool.map(stage_job, [(float(p), yP, Pv) for p in ps])
    return np.array([x[0] for x in r]), np.array([x[1] for x in r]), ''.join(x[2][0] for x in r)

def stage_many_odd(pool, ps, yP, Pv):
    """ps: points in (0,1]; returns stage values there (for odd Pi the stage part is odd)."""
    return stage_many(pool, ps, yP, Pv)

# ---------- PL helpers ----------
def merge(y1, f1, y2, f2):
    """sum of two PL functions as a PL function on the union of nodes."""
    y = np.unique(np.concatenate([y1, y2])); return y, np.interp(y, y1, f1)+np.interp(y, y2, f2)

def lip(y, f): return float(np.abs(np.diff(f)/np.diff(y)).max())
def tvslope(y, f):
    s = np.diff(f)/np.diff(y); return float(np.abs(np.diff(s)).sum())
def normw(dP, dX): return float(max(np.abs(dP).max(), W*np.abs(dX).max()))

def inU(yvP, vP, yvX, vX, yN, PN, tol=1e-12):
    """membership of u = u_N + v in U (v PL on its own nodes; TV of u_Pi' on the union of nodes, exact)."""
    yu, Pu = merge(yN, PN, yvP, vP)
    d = dict(norm_w=normw(vP, vX), Lip_vPi=lip(yvP, vP), Lip_vX=lip(yvX, vX), TV_uPi_prime=tvslope(yu, Pu))
    d['ell'] = max(d['Lip_vPi']/S_P, d['Lip_vX']/S_X)
    d['in_U'] = bool(d['norm_w'] <= R_U*(1+tol) and d['Lip_vPi'] <= S_P*(1+tol) and d['Lip_vX'] <= S_X*(1+tol) and d['TV_uPi_prime'] <= UPS*(1+tol))
    return d

# ---------- J_0 as matrices (kernels of cont.py, adjoint form) ----------
def hats(Y, xs):
    """matrix H[i,j] = phi_j(Y_i), phi_j the PL hat on the (possibly non-uniform) nodes xs."""
    Y = np.asarray(Y, float); n = len(xs); H = np.zeros((len(Y), n))
    k = np.clip(np.searchsorted(xs, Y, side='right')-1, 0, n-2)
    t = (Y-xs[k])/(xs[k+1]-xs[k]); t = np.clip(t, 0, 1)
    inside = (Y >= xs[0]-1e-15) & (Y <= xs[-1]+1e-15)
    H[np.arange(len(Y)), k] = np.where(inside, 1-t, 0); H[np.arange(len(Y)), k+1] += np.where(inside, t, 0)
    return H

def Amat(kds, xs_in, ng=40):
    """A[i,j] = (J_0 phi_j)(p_i), rows = outputs (Pi block then X block) at the kernels' priors p_i = kd['p'],
    columns = hats on xs_in (Pi block then X block). Generalises s3_eps_odd.BN_matrix to any input nodes."""
    m = len(kds); n = len(xs_in); gx, gw = np.polynomial.legendre.leggauss(ng)
    A = np.zeros((2*m, 2*n))
    for i, kd in enumerate(kds):
        p = kd['p']
        br = np.unique(np.clip(np.concatenate([[-1, 1], xs_in/rho-p]), -1, 1))
        E = np.concatenate([(u+v)/2+(v-u)/2*gx for u, v in zip(br[:-1], br[1:])])
        Wt = np.concatenate([(v-u)/2*gw for u, v in zip(br[:-1], br[1:])])
        KPP, KXP, mP, mX = cont.row_kernels(kd, E)
        Ph = hats(rho*(p+E), xs_in)
        A[i, :n] = (KPP*Wt)@Ph; A[m+i, :n] = (KXP*Wt)@Ph
        A[i, n:] = cont.KPX_CONST*(Wt@Ph); A[m+i, n:] = cont.KXX_CONST*(Wt@Ph)
        for yy, a, b in ((rho*(p+1), mP[0], mX[0]), (rho*(p-1), mP[1], mX[1])):
            ph = hats([yy], xs_in)[0]; A[i, :n] += a*ph; A[m+i, :n] += b*ph
    return A

def load_kernels(n):
    import pickle; ps, kds = pickle.load(open(os.path.join(HERE, 'kernels_%d.pkl' % n), 'rb')); return np.asarray(ps), kds

class Bop:
    """B = (I - B_N)^{-1} P J_0, B_N = P J_0 |_{V_N}, V_N = PL on 64 equispaced nodes."""
    def __init__(s):
        s.x64, s.k64 = load_kernels(64); s.BN = Amat(s.k64, s.x64); s.K = np.linalg.inv(np.eye(128)-s.BN); s._c = {}
    def PJ0(s, xs, gP, gX):
        key = (len(xs), float(xs[0]), float(xs[-1]), float(np.sum(xs)))
        if key not in s._c: s._c[key] = Amat(s.k64, np.asarray(xs, float))
        return s._c[key]@np.r_[gP, gX]
    def apply(s, xs, gP, gX):
        z = s.K@s.PJ0(xs, gP, gX); return z[:64], z[64:]
    def slopes(s, zP, zX):
        h = s.x64[1]-s.x64[0]; return np.diff(zP)/h, np.diff(zX)/h

def wnorm_mat(M, n, w=W):
    sc = np.ones(M.shape[0]); sc[M.shape[0]//2:] = w; sc2 = np.ones(M.shape[1]); sc2[M.shape[1]//2:] = w
    return float((np.abs(M)*np.outer(sc, 1/sc2)).sum(1).max())
