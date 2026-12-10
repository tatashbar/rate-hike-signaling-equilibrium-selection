"""CHECKS_47: refine / cross-check a NON-odd fixed point (no symmetrisation anywhere).
Warm start: out/<src>.npy interpolated (cubic) onto the target grid. Model paper (r6_dyn) or gen (gen_dyn, n1).
Reports residual, even part (level shift of Pi, X at p=0), stage diagnostics (kinds, max Dl, min G', min slack) at every prior.
args: model rho a f Np Nm n1 src [scale]   (scale multiplies the even part of the start; default 1)"""
import sys, os, json, numpy as np
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, '..', 'project')); sys.path.insert(0, here)
from scipy.interpolate import CubicSpline
from r2_qcurve import qstar
from r3_qM import qM
from r7_anderson import anderson
model, rho, a, f, Np, Nm, n1, src = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7]), sys.argv[8]
scale = float(sys.argv[9]) if len(sys.argv) > 9 else 1.0
qs = qstar(0.5, 0.99, 0.1, 1.0, rho); qm = qM(0.5, 0.99, 0.1, 1.0, rho, a)[0]; q = qm + f * (qs - qm)
if model == 'paper':
    from r6_dyn import Model; M = Model(rho, q, a, Np=Np, Nm=Nm)
else:
    from gen_dyn import Model; M = Model(rho, q, a, n1=n1, Np=Np, Nm=Nm)
n = len(M.pg)
x0c = np.load(os.path.join(here, 'out', src + '.npy')); n0 = len(x0c) // 2; pg0 = np.linspace(-M.Pb, M.Pb, n0)
R0 = lambda v, m: np.concatenate([-v[:m][::-1], -v[m:][::-1]])
odd0 = (x0c + R0(x0c, n0)) / 2; ev0 = (x0c - R0(x0c, n0)) / 2; x0c = odd0 + scale * ev0
x0 = np.concatenate([CubicSpline(pg0, x0c[:n0])(M.pg), CubicSpline(pg0, x0c[n0:])(M.pg)])
x, it, res = anderson(M, x0, tol=1e-10, maxit=300)
Rv = lambda v: R0(v, n)
ev = (x - Rv(x)) / 2
from scipy.interpolate import CubicSpline as CS
Pi = CS(M.pg, x[:n]); X = CS(M.pg, x[n:])
diag = [M.stage(Pi, X, p, collect=True) for p in M.pg]
kinds = [d['kind'] for d in diag]
out = dict(model=model, rho=rho, a=a, f=f, Np=Np, Nm=Nm, n1=n1, src=src, scale=scale, it=it, res=float(res),
           even_part=float(np.abs(ev).max()), Pi_level_at0=float(x[:n][n // 2]), X_at0=float(x[n:][n // 2]),
           Pi_even_mean=float(ev[:n].mean()), kinds={k: kinds.count(k) for k in set(kinds)},
           Dmax=float(max(d['Dmax'] for d in diag)), Gpmin=float(min(d['Gpmin'] for d in diag)))
if model == 'paper':
    out['slack_min'] = float(min(d['slack'] for d in diag)); out['bandmax'] = float(max(d['bandmax'] for d in diag))
tag = f'{model}_{rho}_{a}_{f}_{Np}_{Nm}_{n1}_from_{src}_s{scale}'
np.save(os.path.join(here, 'out', f'xa_{tag}.npy'), x)
print(json.dumps(out), flush=True)
