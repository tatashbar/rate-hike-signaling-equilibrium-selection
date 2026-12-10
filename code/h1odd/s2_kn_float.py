"""Task 2 (discrete part, float): K_N = ||(I-DT_N)^{-1}||_w and alpha_N = ||DT_N||_w, full space vs odd subspace,
on the grids 32/40 and 64/160 (also 64/40), w = 1/4, norm max(||Pi||, w||X||) as in r16_shrink.bounds.
Odd subspace: basis = values at the positive nodes j >= n/2 (n even, no node at 0); J_odd = L J Q with
(Qz)_j = z_j (j>=n/2), (Qz)_{n-1-j} = -z_j; L = restriction to j >= n/2.  ||Qz||_w = ||z||_w, so the odd operator norm
is the w-norm of the half-size matrix.  Also the spectrum (leading eigenvalues of DT_N) on odd/even subspaces.
Usage: python3 s2_kn_float.py -> ../data/s2_kn_float.json"""
import sys, json, time, os; _H = os.path.dirname(os.path.abspath(__file__)); _P = os.path.join(os.path.dirname(_H), 'project'); sys.path.insert(0, _P); sys.path.insert(0, _H)
import numpy as np
from r13_ia import IA
from r13_disc import Disc
from r13_solve import qof
D = _H + '/'; _X = _P + '/'
W = 0.25

def wnorm(M, n, w=W):
    s = np.ones(M.shape[0]); s[n:] = w
    return float((np.abs(M)*np.outer(s, 1/s)).sum(1).max())

def QL(n):
    h = n//2; Q = np.zeros((2*n, n)); L = np.zeros((n, 2*n))
    for c in range(2):
        for k in range(h):
            j = h+k; Q[c*n+j, c*h+k] = 1; Q[c*n+n-1-j, c*h+k] = -1; L[c*h+k, c*n+j] = 1
    return Q, L

def QLeven(n):
    h = n//2; Q = np.zeros((2*n, n)); L = np.zeros((n, 2*n))
    for c in range(2):
        for k in range(h):
            j = h+k; Q[c*n+j, c*h+k] = 1; Q[c*n+n-1-j, c*h+k] = 1; L[c*h+k, c*n+j] = 1
    return Q, L

res = {}
for (Np, K, xf) in [(32, 40, 'r13_x_32_40.npy'), (64, 40, 'r13_x_64_40.npy'), (64, 160, 'r17_x_64_160.npy')]:
    t = time.time(); n = Np
    M = Disc(q=qof(0.5, 0.1), Np=Np, K=K, Na=2*K+1); x = np.load(_X+xf)
    F0, J0, _ = M.F(IA.c(x)); J = J0.mid; DT = J + np.eye(2*n)
    Q, L = QL(n); Qe, Le = QLeven(n)
    Jo = L@J@Q; DTo = L@DT@Q; Je = Le@J@Qe; DTe = Le@DT@Qe
    o = dict(grid='%d/%d' % (Np, K), residual=float(np.abs(F0.mid).max()),
             KN_full=wnorm(np.linalg.inv(J), n), KN_odd=wnorm(np.linalg.inv(Jo), n//2), KN_even=wnorm(np.linalg.inv(Je), n//2),
             alpha_full=wnorm(DT, n), alpha_odd=wnorm(DTo, n//2), alpha_even=wnorm(DTe, n//2),
             KN_full_unscaled=wnorm(np.linalg.inv(J), n, 1.0), KN_odd_unscaled=wnorm(np.linalg.inv(Jo), n//2, 1.0),
             eig_odd=sorted(np.abs(np.linalg.eigvals(DTo)))[-3:][::-1], eig_even=sorted(np.abs(np.linalg.eigvals(DTe)))[-3:][::-1],
             secs=time.time()-t)
    o['eig_odd'] = [float(v) for v in o['eig_odd']]; o['eig_even'] = [float(v) for v in o['eig_even']]
    res[o['grid']] = o; print(json.dumps(o), flush=True)
    np.save(D+'J_%d_%d.npy' % (Np, K), J)
json.dump(res, open(D+'s2_kn_float.json', 'w'), indent=1)
