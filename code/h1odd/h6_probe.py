"""(H6) in floating point AT u_N ONLY (not uniform over U):
   term 1: TV(T(u_N)_Pi') on [-1,1]
   term 2: TV((B(T(u_N)-u_N))_Pi'), B = (I-B_N)^{-1} P J_0, float proxy B ~ (I-DT_N)^{-1} DT_N P with DT_N the float
           64/160 Jacobian of T_N (code/bound_assist2/J64_160.npy, a Jacobian of F = T_N - I; ||B_N-DT_N||_w = eta ~ 0.003)
u_N = exactly odd 32/40 certified centre (Theorem H). T = continuous map, float (cont.py stage solver, rtol 1e-12).
T(u_N)_Pi' is even (T commutes with the reflection), so TV on [-1,1] = 2 TV on (0,1]; this is checked at a few p<0.
T_Pi'(p) = q[(b+k sg) Pbar'(p) + k Xbar'(p) + k] + (1-q) (Pi_u)'(p), Pbar'(p) = [Pi(rho(p+1)) - Pi(rho(p-1))]/2 exactly;
(Pi_u)' by a central difference of the stage solver with step hfd.
Usage: python3 -I h6_probe.py N hfd     (N samples on (0,1])"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, multiprocessing as mp
import cont, tmap
from cont import rho, beta, kap, sig, q
y, P, X = tmap.uN_odd()

def Pu(p):
    S = cont.Stage(p, y, P); return cont.forward(S)[0]

def g_at(args):
    p, h = args
    d = (Pu(p+h)-Pu(p-h))/(2*h)
    Pbp = 0.5*(np.interp(rho*(p+1), y, P)-np.interp(rho*(p-1), y, P))
    Xbp = 0.5*(np.interp(rho*(p+1), y, X)-np.interp(rho*(p-1), y, X))
    return q*((beta+kap*sig)*Pbp+kap*Xbp+kap)+(1-q)*d

if __name__ == '__main__':
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 200; hfd = float(sys.argv[2]) if len(sys.argv) > 2 else 1e-5
    t0 = time.time()
    ps = np.linspace(1/N, 1.0-hfd, N)
    with mp.Pool(3) as pool:
        g = np.array(pool.map(g_at, [(float(p), hfd) for p in ps]))
        gneg = np.array(pool.map(g_at, [(float(-p), hfd) for p in ps[::max(1, N//8)]]))
        # defect delta = T(u_N) - u_N at the 64 nodes (for term 2)
        y64 = np.linspace(-1, 1, 64)
        TP, TX, kinds = tmap.T(y64, y, P, X, pool)
    even_dev = float(np.abs(gneg-g[::max(1, N//8)]).max())
    tv1_half = float(np.abs(np.diff(g)).sum()); tv1 = 2*tv1_half
    # term 2
    dP = TP-np.interp(y64, y, P); dX = TX-np.interp(y64, y, X)
    J = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'J64_160.npy'))
    n = 64; DT = J+np.eye(2*n); dlt = np.r_[dP, dX]
    Bd = np.linalg.solve(np.eye(2*n)-DT, DT@dlt)
    s2 = np.diff(Bd[:n])/(y64[1]-y64[0]); tv2 = float(np.abs(np.diff(s2)).sum())
    w = np.r_[np.ones(n), 0.25*np.ones(n)]
    alpha = float(np.abs((w[:, None]*DT)/w[None, :]).sum(1).max())
    Umax = 5.86e-4
    o = dict(N=N, hfd=hfd, TV_TuN_Pi_prime=tv1, even_check_maxdev=even_dev, g_min=float(g.min()), g_max=float(g.max()),
             defect_64nodes=dict(Pi=float(abs(dP).max()), X=float(abs(dX).max())), alpha_DT_N_w=alpha,
             normw_Bdelta=float(max(abs(Bd[:n]).max(), 0.25*abs(Bd[n:]).max())), TV_Bdelta_Pi_prime=tv2,
             H6_sum=tv1+tv2, Upsilon_max=Umax, margin=Umax/(tv1+tv2), secs=time.time()-t0)
    print(json.dumps(o, indent=1), flush=True)
    json.dump(dict(o, p=ps.tolist(), g=g.tolist()), open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'h6_probe_%d.json' % N), 'w'), indent=0)
