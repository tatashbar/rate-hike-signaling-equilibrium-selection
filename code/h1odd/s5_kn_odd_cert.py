"""Task 4: certify K_N^odd = ||(I-DT_N)^{-1}|_odd||_w on the 64/160 grid (w = 1/4) by interval arithmetic.
Adapted from project/r17_kn160.py + r16_shrink.py (copied read-only into this folder).
Steps: (1) polish the float centre (as r17); (2) Krawczyk at radius r0 (uniqueness box X0); (3) shrink (Lemma K');
(4) enclose J(X) on the final box; (5) odd restriction Jo = L J(X) Q in interval arithmetic,
    Jo[i,k] = J[i,pos(k)] - J[i,mir(k)]  (i,k over positive nodes of each block; Np even, no node at 0);
(6) A = mid(Jo)^{-1}, ||Jo^{-1}||_w <= ||A||_w/(1-||I-A Jo||_w), all outward rounded (same code as r16_shrink.bounds).
Also re-derives the full-space bound (must reproduce 16.79) and the odd bound on the unshrunk box X0.
Oddness of the fixed point x* itself: x* is the only fixed point in X0; T_N commutes with R exactly (s1_sym, s1b_paths:
mirrored frozen integer structure); R x* lies in R(X_final) which is within r_final + |R xbar - xbar| of xbar; if that is
< r0 then R x* in X0, so R x* = x*. The script checks that inequality.
Usage: python3 s5_kn_odd_cert.py [Np=64] [K=160] [r0=1e-10] [shrink_it=10] -> ../data/s5_kn_odd_<Np>_<K>.json"""
import sys, json, time, os; _H = os.path.dirname(os.path.abspath(__file__)); _P = os.path.join(os.path.dirname(_H), 'project'); sys.path.insert(0, _P); sys.path.insert(0, _H)
import numpy as np
from r13_ia import IA, _up, _dn
from r13_disc import Disc
from r13_solve import qof
from r13_krawczyk import krawczyk, mr_mat
from r16_shrink import shrink, bounds
D = _H + '/'; _X = _P + '/'
eps = np.finfo(float).eps
Np = int(sys.argv[1]) if len(sys.argv) > 1 else 64; K = int(sys.argv[2]) if len(sys.argv) > 2 else 160
r0 = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-10; it = int(sys.argv[4]) if len(sys.argv) > 4 else 10
xf = {(64, 160): 'r17_x_64_160.npy', (32, 40): 'r13_x_32_40.npy', (64, 40): 'r13_x_64_40.npy'}[(Np, K)]
n = Np; h = n//2
pos = np.arange(h, n); mir = n-1-pos

def odd_restrict(JX):
    """Jo = L JX Q, rigorous (interval subtraction)."""
    rows = np.concatenate([pos, n+pos]); cp = np.concatenate([pos, n+pos]); cm = np.concatenate([mir, n+mir])
    a = IA(JX.lo[np.ix_(rows, cp)], JX.hi[np.ix_(rows, cp)]); b = IA(JX.lo[np.ix_(rows, cm)], JX.hi[np.ix_(rows, cm)])
    return a-b

def bounds_half(A, aB, w):
    """same as r16_shrink.bounds, with the weight split at the half size."""
    N = A.shape[0]; s = np.ones(N); s[N//2:] = w; fac = np.outer(s, 1.0/s); facu = _up(fac*(1+4*eps))
    nB = float(_up((_up(aB*facu)).sum(1).max()*(1+(N+2)*eps))); nA = float(_up((_up(np.abs(A)*facu)).sum(1).max()*(1+(N+2)*eps)))
    return dict(normA=nA, normIminusAJ=nB, bound=float(_up(nA/_dn(1.0-nB))) if nB < 1 else None)

def odd_bound(JX):
    Jo = odd_restrict(JX); A = np.linalg.inv(Jo.mid); AJ = mr_mat(A, Jo); Id = np.eye(A.shape[0])
    aB = np.maximum(np.abs(_dn(Id-AJ.hi)), np.abs(_up(Id-AJ.lo)))
    return dict(w_quarter=bounds_half(A, aB, 0.25), unscaled=bounds_half(A, aB, 1.0),
                float_estimate=float((np.abs(np.linalg.inv(Jo.mid))*np.outer(np.r_[np.ones(h), 0.25*np.ones(h)], 1/np.r_[np.ones(h), 0.25*np.ones(h)])).sum(1).max()),
                max_width_Jo=float((Jo.hi-Jo.lo).max()))

t = time.time(); M = Disc(q=qof(0.5, 0.1), Np=Np, K=K, Na=2*K+1); x = np.load(_X+xf)
for i in range(6):
    Fv, J, _ = M.F(IA.c(x)); r = Fv.mid
    if abs(r).max() < 1e-15: break
    x = x-np.linalg.solve(J.mid, r)
np.save(D+'s5_x_%d_%d.npy' % (Np, K), x)
Rx = -np.concatenate([x[:n][::-1], x[n:][::-1]]); odd_dev = float(np.abs(Rx-x).max())
ok, lhs, FX, kinds, secs, res, aB = krawczyk(M, x, np.full(len(x), r0))
o = dict(grid='%d/%d' % (Np, K), r0=r0, kraw_ok=ok, kraw_ratio=float((lhs/r0).max()), residual=res, centre_odd_dev=odd_dev)
print(json.dumps(o), flush=True)
if ok:
    X0 = IA(x-r0, x+r0); _, JX0, _ = M.F(X0, box=True)
    o['odd_on_X0'] = odd_bound(JX0); print('odd bound on X0:', json.dumps(o['odd_on_X0']), flush=True)
    A, r, aB, hist = shrink(M, x, r0, it=it)
    X = IA(x-r, x+r); _, JX, _ = M.F(X, box=True); AJ = mr_mat(A, JX); Id = np.eye(len(x))
    aBf = np.maximum(np.abs(_dn(Id-AJ.hi)), np.abs(_up(Id-AJ.lo)))
    o.update(r_final=float(r.max()), shrink_hist=hist, full_w_quarter=bounds(M, A, aBf, 0.25))
    o['odd_on_Xfinal'] = odd_bound(JX)
    o['xstar_odd_argument'] = dict(r_final_plus_dev=float(r.max())+odd_dev, r0=r0, holds=bool(float(r.max())+odd_dev < r0))
o['secs'] = time.time()-t
print(json.dumps(o), flush=True)
json.dump(o, open(D+'s5_kn_odd_%d_%d.json' % (Np, K), 'w'), indent=1, default=float)
