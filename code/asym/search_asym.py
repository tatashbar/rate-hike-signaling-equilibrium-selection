"""CHECKS_47: past the point where the even eigenvalue of DT crosses 1, is there a non-odd fixed point (pitchfork)?
Start Anderson (paper's routine) from x* + amp * v_even (leading even eigenvector of the saved J, sup-normalised) and
report where it ends: distance to x*, size of the even part of the limit, residual.
args: rho a f Np Nm amp"""
import sys, os, json, numpy as np
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, '..', 'project'))
from r6_dyn import Model
from r2_qcurve import qstar
from r3_qM import qM
from r7_anderson import anderson
rho, a, f, Np, Nm, amp = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6])
qs = qstar(0.5, 0.99, 0.1, 1.0, rho); qm = qM(0.5, 0.99, 0.1, 1.0, rho, a)[0]; q = qm + f * (qs - qm)
M = Model(rho, q, a, Np=Np, Nm=Nm); n = len(M.pg)
tag = f'paper_{rho}_{a}_{f}_{Np}_{Nm}_1'
J = np.load(os.path.join(here, 'out', f'J_{tag}.npy')); xs = np.load(os.path.join(here, 'out', f'x_{tag}.npy'))
Rv = lambda v: np.concatenate([-v[:n][::-1], -v[n:][::-1]]); xs = (xs + Rv(xs)) / 2
w, V = np.linalg.eig(J); k = np.argmax(np.abs(w)); v = V[:, k].real; v = (v - Rv(v)) / 2; v /= np.abs(v).max()
x, it, res = anderson(M, xs + amp * v, tol=1e-10, maxit=300)
d = x - xs
out = dict(f=f, amp=amp, lead_ev=float(w[k].real), it=it, res=float(res), dist=float(np.abs(d).max()),
           even_part_limit=float(np.abs(x - Rv(x)).max() / 2), proj_on_v=float(d @ v / (v @ v)),
           xs_supnorm=float(np.abs(xs).max()))
np.save(os.path.join(here, 'out', f'xasym_{f}_{amp}.npy'), x)
print(json.dumps(out), flush=True)
