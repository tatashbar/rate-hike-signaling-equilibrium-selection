"""(H5) first part, LINEARIZED, by linear programming over a discretization of U (float, not an enclosure):
      Lip(T(u)-T(u_N))_c <= L_s ||v||_w + L_1 s_c ell(v),   c = Pi, X,   ell(v) = max(Lip v_Pi/s_Pi, Lip v_X/s_X).
T(u) - T(u_N) is replaced by J_0 v (adjoint kernels, kern.py), read on n equispaced output nodes: the slope of J_0 v on
output cell k is g_k . v (A_{n<-n}). v ranges over PL functions on the same n nodes in U (as in h5_lp.py, constraint
levels shrunk by 1e-4). For each cell k, component c and sign:
  (a) worst case M_k = max_v g_k . v                                   (linearized sup over U of the cell slope)
  (b) F_k = max_v [ g_k . v - L_s ||v||_w - L_1 s_c ell(v) ] at the thresholds (L_s, L_1) = (10, 0.8); F <= 0 means the
      inequality holds at every v in the discretized U (for the linearization)
  (c) L_s needed for given L_1 (0.8 and 0.05): max over t in {r, r/4, r/16, r/64, r/256} of
      max_v { g_k . v - L_1 s_c ell(v) : v in U, ||v||_w <= t } / t   (a lower estimate of the needed L_s)
Cell slopes on the n-grid are mean slopes, so all values are lower estimates of the Lipschitz constants.
Usage: python3 -I h5_ls_lp.py n (default 128)   -> h5_ls_lp_<n>.json"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import linprog
from scipy import sparse
import hyplib as H
import h5_lp
from hyplib import W
SHR = h5_lp.SHR; R_U = H.R_U*SHR; S_P = H.S_P*SHR; S_X = H.S_X*SHR
OPT = dict(primal_feasibility_tolerance=1e-10, dual_feasibility_tolerance=1e-10)

def extend(cons, n, xn, cvec, Ls, L1, sc, tcap=None):
    """add variables tn (>= ||v||_w) and tl (>= ell(v)); objective  max cvec.v - Ls tn - L1 sc tl."""
    Aub, bub, bounds, Aeq, beq, m, _ = cons; h = xn[1]-xn[0]
    nv = Aub.shape[1]; N = nv+2
    Aub2 = sparse.hstack([Aub, sparse.csr_matrix((Aub.shape[0], 2))]).tocsr()
    I = sparse.eye(n); Dn = sparse.diags([-1, 1], [0, 1], shape=(n-1, n))
    def row(blkP, blkX, ctn, ctl, k):
        return sparse.hstack([blkP, blkX, sparse.csr_matrix((k, m)), sparse.csr_matrix(np.full((k, 1), ctn)), sparse.csr_matrix(np.full((k, 1), ctl))])
    Z = lambda k: sparse.csr_matrix((k, n))
    R = []
    for sg in (1, -1):
        R.append(row(sg*I, Z(n), -1.0, 0.0, n)); R.append(row(Z(n), sg*W*I, -1.0, 0.0, n))
        R.append(row(sg*Dn/(h*S_P), Z(n-1), 0.0, -1.0, n-1)); R.append(row(Z(n-1), sg*Dn/(h*S_X), 0.0, -1.0, n-1))
    A = sparse.vstack([Aub2]+R).tocsr(); b = np.r_[bub, np.zeros(A.shape[0]-Aub2.shape[0])]
    bnds = list(bounds)+[(0, tcap), (0, None)]
    Aeq2 = None if Aeq is None else sparse.hstack([Aeq, sparse.csr_matrix((Aeq.shape[0], 2))]).tocsr()
    c = np.r_[-cvec, np.zeros(m), Ls, L1*sc]
    r = linprog(c, A_ub=A, b_ub=b, A_eq=Aeq2, b_eq=beq, bounds=bnds, method='highs', options=OPT)
    if r.status != 0: raise RuntimeError(r.message)
    return -r.fun, r.x

if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 128
    t0 = time.time(); y, P, X = H.uN(); xn, kn = H.load_kernels(n); h = xn[1]-xn[0]
    Ann = H.Amat(kn, xn); Dk = (np.eye(n, k=1)-np.eye(n))[:-1]/h
    cons = h5_lp.constraints(n, xn, y, P, odd=False)
    out = dict(n=n)
    for comp, off, sc in (('Pi', 0, S_P), ('X', n, S_X)):
        g = Dk@Ann[off:off+n]
        Mk = []; Fk = []; Ls08 = []; Ls005 = []
        for k in range(n-1):
            best = dict(M=-1, F=-1e9, L08=0, L005=0)
            for sg in (1, -1):
                cv = sg*g[k]
                fM, xM = h5_lp.lp(-cv, cons); fM = -fM
                if fM > best['M']: best.update(M=fM, M_norm=H.normw(xM[:n], xM[n:2*n]), M_ell=max(H.lip(xn, xM[:n])/H.S_P, H.lip(xn, xM[n:2*n])/H.S_X))
                fF, _ = extend(cons, n, xn, cv, 10.0, 0.8, sc); best['F'] = max(best['F'], fF)
                for L1, key in ((0.8, 'L08'), (0.05, 'L005')):
                    for t in (R_U, R_U/4, R_U/16, R_U/64, R_U/256):
                        f, _ = extend(cons, n, xn, cv, 0.0, L1, sc, tcap=t); best[key] = max(best[key], f/t)
            Mk.append(best['M']); Fk.append(best['F']); Ls08.append(best['L08']); Ls005.append(best['L005'])
            if k % 32 == 0: print('%s cell %d: M %.3e F %.3e Ls(L1=.8) %.3f Ls(L1=.05) %.3f' % (comp, k, best['M'], best['F'], best['L08'], best['L005']), flush=True)
        i = int(np.argmax(Mk))
        out[comp] = dict(M_max=float(max(Mk)), M_cell=[float(xn[i]), float(xn[i+1])], F_max_at_thresholds=float(max(Fk)),
                         Ls_needed_L1_0p8=float(max(Ls08)), Ls_needed_L1_0p05=float(max(Ls005)),
                         cell_Ls_needed_L1_0p8=[float(xn[int(np.argmax(Ls08))])], M_per_cell=Mk)
        print('%s: linearized worst-case Lip(J_0 v) over U = %.4e at p in [%.3f,%.3f]; max F at (10, 0.8) = %.3e; L_s needed: %.3f (L1=0.8), %.3f (L1=0.05)' %
              (comp, max(Mk), xn[i], xn[i+1], max(Fk), max(Ls08), max(Ls005)), flush=True)
    out['secs'] = time.time()-t0
    json.dump(out, open(os.path.join(H.HERE, 'h5_ls_lp_%d.json' % n), 'w'), indent=0)
    print('done in %.0fs' % out['secs'])
