"""Task 1: symmetry checks (float).
(a) the certified fixed points (32/40 and 64/160) are odd in Pi and X;
(b) T_N commutes with R: (Rx)_j = -x_{n-1-j} (each block), at the fixed point and at random NON-odd points;
    also D T_N(Rx) = R DT_N(x) R, and the frozen path structure of node j mirrors that of node n-1-j;
(c) P (PL interpolation on symmetric nodes) maps odd functions to odd functions;
(d) J_0 (h1-proof kernels) commutes with R: k_{-p}(-e) = k_p(e), masses swap (Tp(p) = -Tm(-p) sign conv. checked),
    hence B = (I-B_N)^{-1} P J_0 and A = I + B preserve oddness.
Usage: python3 s1_sym.py  (writes ../data/s1_sym.json)"""
import sys, json, time, os; _H = os.path.dirname(os.path.abspath(__file__)); _P = os.path.join(os.path.dirname(_H), 'project'); sys.path.insert(0, _P); sys.path.insert(0, _H)
import numpy as np
from fractions import Fraction as Fr
from r13_ia import IA
from r13_disc import Disc
from r13_solve import qof
D = _H + '/'; _X = _P + '/'
out = {}

def Rv(x, n):
    return -np.concatenate([x[:n][::-1], x[n:][::-1]])

def Rperm(n):
    N = 2*n; Rm = np.zeros((N, N))
    for j in range(n):
        Rm[j, n-1-j] = -1; Rm[n+j, n+n-1-j] = -1
    return Rm

for (Np, K, xf) in [(32, 40, 'r13_x_32_40.npy'), (64, 160, 'r17_x_64_160.npy')]:
    t = time.time()
    x = np.load(_X+xf); n = Np
    o = dict(grid='%d/%d' % (Np, K))
    o['odd_dev_Pi'] = float(np.abs(x[:n]+x[:n][::-1]).max()); o['odd_dev_X'] = float(np.abs(x[n:]+x[n:][::-1]).max())
    o['sup_Pi'] = float(np.abs(x[:n]).max()); o['sup_X'] = float(np.abs(x[n:]).max())
    M = Disc(q=qof(0.5, 0.1), Np=Np, K=K, Na=2*K+1)
    F0, J0, kinds = M.F(IA.c(x))
    o['residual'] = float(np.abs(F0.mid).max())
    o['kinds'] = ''.join(k[0] for k in kinds)
    o['kinds_mirror'] = all({'t': 't', 'h': 'l', 'l': 'h'}[kinds[j][0]] == kinds[n-1-j][0] for j in range(n))
    # frozen path structure mirrors
    mir = True; det = []
    for j in range(n):
        a = M.segs[j]; b = M.segs[n-1-j]
        sa = sorted([[(('m0' if isinstance(s[0], str) else -s[0]), -s[1], s[2]) for s in br] for br in a], key=str)
        sb = sorted([[(('m0' if isinstance(s[0], str) else s[0]), s[1], s[2]) for s in br] for br in b], key=str)
        if sa != sb: mir = False; det.append(j)
    o['path_structure_mirrors'] = mir; o['path_mismatch_nodes'] = det
    Rm = Rperm(n)
    J = J0.mid
    o['comm_J_at_fixed_point'] = float(np.abs(Rm@J@Rm - J).max())
    o['F_at_fixed_point_odd_dev'] = float(np.abs(Rv(F0.mid, n) - F0.mid).max())
    # random non-odd points: F(Rx) vs R F(x), with path structure frozen as above (the map M_N)
    rng = np.random.default_rng(1)
    devF = []; devJ = []
    for amp in (1e-6, 1e-4):
        d = rng.standard_normal(2*n)*amp
        y = x + d; Ry = Rv(y, n)
        Fa, Ja, _ = M.F(IA.c(y)); Fb, Jb, _ = M.F(IA.c(Ry))
        devF.append(float(np.abs(Fb.mid - Rv(Fa.mid, n)).max())); devJ.append(float(np.abs(Jb.mid - Rm@Ja.mid@Rm).max()))
        o['nonodd_amp_%g' % amp] = dict(dev_F=devF[-1], dev_J=devJ[-1], F_scale=float(np.abs(Fa.mid).max()))
    o['secs'] = time.time()-t
    out[o['grid']] = o; print(json.dumps(o), flush=True)

# (c) P preserves oddness
xs = np.linspace(-1, 1, 64); yy = np.linspace(-1, 1, 2001)
f = lambda y: np.sin(3*y) + y**3
Pf = np.interp(yy, xs, f(xs)); out['P_odd_dev'] = float(np.abs(Pf + Pf[::-1]).max())
out['nodes_symmetric_dev'] = float(np.abs(xs + xs[::-1]).max())
print('P odd dev', out['P_odd_dev'], flush=True)

# (d) J_0 kernels: k_{-p}(-e) = k_p(e)
from cont import kernel_data, row_kernels
e = np.linspace(-0.999, 0.999, 801)
kd_dev = []
for p in (0.3, 0.7123, 0.97):
    a = kernel_data(p); b = kernel_data(-p)
    KPa, KXa, mPa, mXa = row_kernels(a, e); KPb, KXb, mPb, mXb = row_kernels(b, -e)
    rec = dict(p=p, kind=(a['kind'], b['kind']), dev_KPP=float(np.abs(KPa-KPb).max()), dev_KXP=float(np.abs(KXa-KXb).max()),
               scale=float(np.abs(KPa).max()), mass_p=(mPa, mXa), mass_mp=(mPb, mXb),
               mass_dev=float(max(abs(mPa[0]-mPb[1]), abs(mPa[1]-mPb[0]), abs(mXa[0]-mXb[1]), abs(mXa[1]-mXb[0]))))
    kd_dev.append(rec); print(json.dumps(rec), flush=True)
out['J0_kernel_symmetry'] = kd_dev
json.dump(out, open(D+'s1_sym.json', 'w'), indent=1)
