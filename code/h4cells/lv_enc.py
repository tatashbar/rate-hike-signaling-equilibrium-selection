"""Interval enclosure of the adjoint psi along a lambda path, and of A = psi Phi_D/Delta (first milestone).
Builds on the paper's r14_enc.Enc (lambda enclosures by Lemma P comparisons). Copies of its path_steps / run_paths are
patched (by source text) only to RECORD per-step data: the m range of each step and the lambda enclosure on it."""
import sys, os, inspect, textwrap, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import r14_enc as R
from r14_enc import Enc, Phi, lamstar
from r13_ia import IA, _up, _dn
INF = np.inf

def _patch(fn, pairs):
    src = textwrap.dedent(inspect.getsource(fn))
    for a, b in pairs:
        assert src.count(a) == 1, a
        src = src.replace(a, b)
    ns = dict(R.__dict__); exec(src, ns); return ns[fn.__name__]

path_steps_rec = _patch(Enc.path_steps, [
    ("Dv.append(D); Dlv.append(Dl_)", "Dv.append(D); Dlv.append(Dl_); s._mlo.append(lo.copy()); s._mhi.append(hi.copy())"),
    ("fr=(np.arange(1,S+1)/S)**(g if graded else 1)", "fr=(1-(1-np.arange(1,S+1)/S)**3) if graded=='end' else (np.arange(1,S+1)/S)**(g if graded else 1)")])
node_rec = _patch(Enc.node, [("paths.append(('an',[(e,0.0,True),(0.0,-e,False)]))", "paths.append(('an',[(e,0.0,True),(0.0,-e*0.5,False),(-e*0.5,-e,'end')]))")])
run_paths_rec = _patch(Enc.run_paths, [
    ("Lam=IA(lamlo,lamhi); f=", "Lam=IA(lamlo,lamhi); s._lam.append((lamlo.copy(),lamhi.copy(),L.copy(),U.copy())); f=")])

def pad_exp(x):          # outward enclosure of exp on float array x (numpy exp is accurate to < 1 ulp)
    e = np.exp(x); return _dn(_dn(e)), _up(_up(e))

class EncR(Enc):
    path_steps = path_steps_rec
    run_paths = run_paths_rec
    node = node_rec
    def path_data(s, p, S=1000, g=2, wD=0.0, wDe=0.0):
        """per path: dict with per-step arrays mlo, mhi, H (IA), D (IA), Delta (IA), Lam (IA over step), Lend (IA at step end)."""
        s._mlo = []; s._mhi = []
        kd, start, res = s.node(0, S, g, p=p)
        mlo = s._mlo; mhi = s._mhi
        out = []; k = 0
        for (pk, Hl, Hh, D, Dl, dn, ID, SFl) in res:
            nseg = 0; n = len(Hl)
            # segments of this path were appended in order; concatenate those covering n steps
            lo = []; hi = []; cnt = 0
            while cnt < n: lo.append(mlo[k]); hi.append(mhi[k]); cnt += len(mlo[k]); k += 1
            lo = np.concatenate(lo); hi = np.concatenate(hi)
            s._lam = []
            if wD > 0 or wDe > 0:      # widen to the set U: |delta D| <= wD, |delta Delta| <= wDe (lv PLAN section 1)
                D = IA(np.maximum(_dn(D.lo - wD), 0.0), _up(D.hi + wD)); Dl = IA(_dn(Dl.lo - wDe), _up(Dl.hi + wDe))
                if np.any((Dl.lo <= 0) & (Dl.hi >= 0) & (pk != 'tz')): raise ValueError('Delta sign lost after widening')
                SFl = np.zeros_like(SFl)      # the O accumulator is not used by the kernel; switch off its second-order form
                if pk == 'an':
                    w = float(start.hi[0]) - 0.5; dmin = s.EPS/(w*w)                 # recover delta_min used by node()
                    dmin2 = float(_dn(dmin - wDe));
                    if dmin2 <= 0: raise ValueError('anchor Delta after widening')
                    start = IA(np.array([0.5]), np.array([_up(0.5 + _up(np.sqrt(_up(s.EPS/dmin2))))]))
            st = [np.stack([v]) for v in (Hl, Hh, D.lo, D.hi, Dl.lo, Dl.hi, dn.lo, dn.hi, ID.lo, ID.hi, SFl)]
            aP, aX, mw = s.run_paths(st, np.array([float(start.lo[0])]), np.array([float(start.hi[0])]), np.array([pk == 'tz']))
            Lam = IA(np.array([t[0][0] for t in s._lam]), np.array([t[1][0] for t in s._lam]))
            Lend = IA(np.array([t[2][0] for t in s._lam]), np.array([t[3][0] for t in s._lam]))
            out.append(dict(kind=pk, mlo=lo, mhi=hi, H=IA(Hl, Hh), D=D, Delta=Dl, Lam=Lam, Lend=Lend, O=aP[0], start=start))
        return kd, out

def Phi_l(l, D): return -(D/((2.0*l-1.0)*(2.0*l-1.0))) - (1.0-D)
def Phi_D(l, D): return (1.0-l)/(2.0*l-1.0) + l

def lin_step(y0, cI, kI, H):
    """Enclosure of y(t), t in [0,H] (range over the step) and of y(H) for y' = c(t) y + k(t), c in cI, k in kI (intervals),
    y(0) in y0. Centred form: c = cm + e, |e| <= dc; a-priori |y| <= M; e y absorbed into k. All outward rounded."""
    cm = float(cI.mid); dc = float(_up(max(cI.hi - cm, cm - cI.lo)))
    Hh = float(H.hi); cabs = max(abs(float(cI.lo)), abs(float(cI.hi))); K = max(abs(float(kI.lo)), abs(float(kI.hi)))
    y0m = max(abs(float(y0.lo)), abs(float(y0.hi)))
    M = _up(_up(y0m + _up(Hh*K)) * pad_exp(_up(cabs*Hh))[1])
    kk = kI + IA(-_up(dc*M), _up(dc*M))
    def at(t):           # t: IA in [0, H]
        x = IA.c(cm)*t; elo, _ = pad_exp(x.lo); _, ehi = pad_exp(x.hi); E = IA(elo, ehi)
        if abs(cm) > 1e-12:
            G = (E - 1.0)/IA.c(cm)          # (e^{cm t}-1)/cm >= 0, monotone in t
        else:
            G = t*IA(1.0 - 1e-6, 1.0 + 1e-6) if abs(cm*Hh) < 1e-8 else (E - 1.0)/IA.c(cm)
        G = IA(np.maximum(G.lo, 0.0), G.hi)
        return E*y0 + G*kk
    yend = at(IA.c(H.hi)).hull(at(IA.c(H.lo)))
    yrng = at(IA(0.0, H.hi)).hull(y0)
    return yend, yrng

def adjoint(pd, wfun):
    """psi along one path (pd from path_data), integrated from the far end (psi=0) back to the start.
    psi' = -a psi - w in m, a = Phi_l(lam,D)/Delta. Path steps are in path order (start -> end), step i covers [mlo_i, mhi_i].
    Returns per-step enclosures of psi over the step and at the step's start-side end."""
    n = len(pd['mlo']); D = pd['D']; De = pd['Delta']; Lam = pd['Lam']
    # direction of the path in m on each step
    sgn = np.sign(pd['mhi'] - pd['mlo'])  # always >= 0; use the order of the steps instead
    m_start = 0.5*(pd['mlo'][0] + pd['mhi'][0]); m_end = 0.5*(pd['mlo'][-1] + pd['mhi'][-1])
    psi_rng = [None]*n; psi_b = [None]*n
    y = IA.c(0.0)
    for i in range(n-1, -1, -1):
        Di = D[i]; Dei = De[i]; Li = Lam[i]
        if float(Li.lo) <= 0.5:      # the step touching the anchor start (lambda = 1/2): handled by the local analysis
            break
        a = Phi_l(Li, Di)/Dei
        mI = IA(pd['mlo'][i], pd['mhi'][i]); w = wfun(mI, Di, Dei, Li)
        sigma = 1.0 if m_end > m_start else -1.0      # path direction in m (anchored paths are monotone)
        # backward variable t: dm/dt = -sigma ; dpsi/dt = -sigma psi'(m) = sigma (a psi + w)
        cI = a*sigma; kI = w*sigma
        yend, yr = lin_step(y, cI, kI, pd['H'][i])
        psi_rng[i] = yr; psi_b[i] = yend; y = yend
    return psi_rng, psi_b
