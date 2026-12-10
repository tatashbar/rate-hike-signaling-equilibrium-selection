"""Exact (float) eps = ||(I-P)J_0||_w for P = PL interpolation on Nc nodes of [-1,1], from the kernels of J_0."""
import sys, os, json, numpy as np, multiprocessing as mpc
_H = os.path.dirname(os.path.abspath(__file__)); _P = os.path.join(os.path.dirname(_H), 'project'); sys.path.insert(0, _P); sys.path.insert(0, _H)
from cont import *
W = 0.25

def pieces_integral(fun, bps, lo, hi, nper=1500):
    """int_lo^hi |fun(e)| de, splitting at breakpoints, cosine-clustered nodes on each piece."""
    pts = np.unique(np.clip(np.concatenate([[lo, hi], bps]), lo, hi))
    tot = 0.0
    tau = np.linspace(0, 1, nper+1); s = (1-np.cos(np.pi*tau))/2; ds = np.pi/2*np.sin(np.pi*tau)
    for u, v in zip(pts[:-1], pts[1:]):
        if v-u < 1e-15: continue
        x = u+(v-u)*s
        x = np.clip(x, u+(v-u)*1e-12, v-(v-u)*1e-12)
        g = np.abs(fun(x))*ds*(v-u)
        tot += np.trapezoid(g, tau)
    return tot

def comb_norms(kds, t, h):
    """kds=(kd_p, kd_a, kd_b); returns (epsPi, epsX) at p=a+t h."""
    kp, ka, kb = kds
    sa = t*h; sb = -(1-t)*h          # e' -> e_a = e'+sa, e_b = e'+sb
    def one(e, kd):
        inside = (e > -1) & (e < 1)
        KPP, KXP, mP, mX = row_kernels(kd, np.clip(e, -1+1e-13, 1-1e-13))
        return np.where(inside, KPP, 0.0), np.where(inside, KXP, 0.0)
    def combP(e):
        a = one(e, kp)[0]; b = one(e+sa, ka)[0]; c = one(e+sb, kb)[0]
        return a-(1-t)*b-t*c
    def combX(e):
        a = one(e, kp)[1]; b = one(e+sa, ka)[1]; c = one(e+sb, kb)[1]
        return a-(1-t)*b-t*c
    bps = np.array([-1, 1, -1-sa, 1-sa, -1-sb, 1-sb])
    lo, hi = -1-h, 1+h
    LP = pieces_integral(combP, bps, lo, hi); LX = pieces_integral(combX, bps, lo, hi)
    # X-input: constant box kernels c on [-1,1]: L1 of comb = c * 4 t(1-t) h (edges separated)
    boxL1 = 4*t*(1-t)*h
    LPX = KPX_CONST*boxL1; LXX = KXX_CONST*boxL1
    # point masses
    mPp = [row_kernels(kd, np.array([0.0]))[2] for kd in kds]
    mXp = [row_kernels(kd, np.array([0.0]))[3] for kd in kds]
    wts = (1.0, 1-t, t)
    TP = sum(w*(abs(m[0])+abs(m[1])) for w, m in zip(wts, mPp))
    TX = sum(w*(abs(m[0])+abs(m[1])) for w, m in zip(wts, mXp))
    eP = LP+LPX/W+TP
    eX = W*(LX+LXX/W+TX)
    return eP, eX, dict(LP=LP, LX=LX, LPX=LPX, LXX=LXX, TP=TP, TX=TX)

def _kd(p): return kernel_data(p)

if __name__ == '__main__':
    Nc = int(sys.argv[1]) if len(sys.argv) > 1 else 64
    nt = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    cells = [int(c) for c in sys.argv[3].split(',')] if len(sys.argv) > 3 else list(range(Nc-1))
    xs = np.linspace(-1, 1, Nc); h = xs[1]-xs[0]
    ps = sorted(set([xs[c] for c in cells]+[xs[c+1] for c in cells]+[xs[c]+k/nt*h for c in cells for k in range(1, nt)]))
    with mpc.Pool(4) as pool: kds = pool.map(_kd, ps)
    D = {round(p, 14): kd for p, kd in zip(ps, kds)}
    res = []
    for c in cells:
        for k in range(1, nt):
            t = k/nt; p = xs[c]+t*h
            eP, eX, det = comb_norms((D[round(p, 14)], D[round(xs[c], 14)], D[round(xs[c+1], 14)]), t, h)
            res.append((c, t, p, eP, eX, det)); print('cell %2d t=%.3f p=%+.4f kind=%s epsPi=%.5f epsX=%.5f  LP=%.5f LX=%.5f TP=%.1e TX=%.1e' % (c, t, p, D[round(p,14)]['kind'], eP, eX, det['LP'], det['LX'], det['TP'], det['TX']), flush=True)
    eP = max(r[3] for r in res); eX = max(r[4] for r in res)
    print('Nc=%d  max epsPi=%.5f  max epsX=%.5f  eps=%.5f' % (Nc, eP, eX, max(eP, eX)))
    json.dump([dict(cell=r[0], t=r[1], p=r[2], epsPi=r[3], epsX=r[4], **r[5]) for r in res],
              open(os.path.join(_H, 'eps_copy_%d_%d.json' % (Nc, nt)), 'w'), indent=0)
