"""Stationary solution with frozen-rate risk q replaced by a ONE-SIDED floor in floor periods
(MPBE play of Theorem N in unconstrained periods; max rule or family-A play in floor periods).

Model (paper, Section 2, with the constrained block replaced). Shocks: e = n1 copies, nu = n2 copies of U[-1,1]
(Assumption LRb, s = n1/(n1+n2)). Unknowns Pi(p) = E[pi | p], X(p) = E[x | p] on the reachable priors
|p| <= Pbar = rho n1/(1-rho). In every period, with Pt(m) = E[Pi(rho theta) | m] and Xt(m) = E[X(rho theta) | m],
  G(m) = Xt + sigma Pt,  H(m) = s m + G + (beta/kappa) Pt,  pi/kappa = H(belief) - r,  x + nu = z + G(belief) - r,
  r = sigma i - p (scaled rate), z = e + nu (stage type, relative to the prior).
Unconstrained period (prob 1-q): the D1 increasing-separating play of Theorem N (code copied from
split/code/gap_calib/nlmpbe.py, stage()).
Floor-regime period (prob q), MODE:
  freeze : sigma i = 0 for every type (the paper's constrained block).
  max    : sigma i = max(-phi, p + r*(z)), r* the unconstrained play at the same prior; types below the floor pool.
  poolA  : the lowest types pool at the floor up to the type z_p that is indifferent between the pool (pooled beliefs)
           and its unconstrained rate (family A of the hard-floor supplement, with Theorem N play above the pool);
           falls back to 'max' at priors where no such z_p exists (counted in the output).
Identity used (law of iterated expectations over the public's information): for ANY play in a period,
  E[x | p] = Xbar + sigma Pibar + p - E[sigma i | p],  E[pi | p] = beta Pibar + kappa E[x | p],
so the floor-regime outcomes depend on its play only through the expected rate I_c(p) = E[sigma i | p, floor regime].
We use X_c = X_u + (I_u - I_c), Pi_c = Pi_u + kappa (I_u - I_c), with I_u = E[p + r*].

Run: python3 -I onesided.py n1 n2 rho kappa sigma a q MODE phi [tag]
"""
import sys, os, json, time, numpy as np
from math import comb, factorial
from scipy.integrate import solve_ivp
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
beta = 0.99


def sumunif_pdf(x, n):
    y = (np.asarray(x, float) + n) / 2.0; out = np.zeros_like(y)
    for k in range(n + 1):
        out += (-1) ** k * comb(n, k) * np.clip(y - k, 0, None) ** (n - 1)
    return out / factorial(n - 1) / 2.0


def u_plus(D, a):
    return ((2 * D + a) + np.sqrt(np.maximum(a * (a + 4 * D * (1 - D)), 0))) / (2 * (1 + a))


class Model:
    def __init__(self, n1, n2, rho, kap, sig, a, grid=None):
        self.n1, self.n2, self.rho, self.kap, self.sig, self.a = n1, n2, rho, kap, sig, a
        s = n1 / (n1 + n2); self.s = s; M = n1 + n2; self.M = M; self.Pbar = rho * n1 / (1 - rho)
        NP, NZ, NE = grid or tuple(map(int, os.environ.get('NLGRID', '161,601,801').split(',')))
        self.NP, self.NZ, self.NE = NP, NZ, NE
        self.ps = np.linspace(-self.Pbar, self.Pbar, NP); self.zs = np.linspace(-M, M, NZ); self.es = np.linspace(-n1, n1, NE)
        fe = sumunif_pdf(self.es, n1) if n1 > 1 else np.where(np.abs(self.es) <= 1, 0.5, 0.0)
        fnu = (lambda x: sumunif_pdf(x, n2)) if n2 > 1 else (lambda x: np.where(np.abs(x) <= 1, 0.5, 0.0))
        W = fe[None, :] * fnu(self.zs[:, None] - self.es[None, :])
        for i in np.where(W.sum(1) <= 0)[0]:
            W[i, np.argmin(np.abs(self.es - s * self.zs[i]))] = 1.0
        fz = W.sum(1); W = W / fz[:, None]
        self.W = W; self.fz = fz / fz.sum(); self.we = fe / fe.sum()
        self.cumfz = np.cumsum(self.fz)

    # ---- unconstrained stage play (Theorem N), copied from gap_calib/nlmpbe.py with the prior p general
    def stage(self, p, Pi, Xf):
        zs, ps, W, a, NZ = self.zs, self.ps, self.W, self.a, self.NZ
        s, kap, sig, rho = self.s, self.kap, self.sig, self.rho
        th = rho * (p + self.es)
        Pt = W @ np.interp(th, ps, Pi); Xt = W @ np.interp(th, ps, Xf)
        G = Xt + sig * Pt; H = s * zs + G + (beta / kap) * Pt
        Dl = np.gradient(H - G, zs); Gp = np.gradient(G, zs); Hp = np.gradient(H, zs)
        Delta = zs + G - H
        rFI = (H + a * (zs + G)) / (1 + a)

        def rhs(z, r):
            Hz = np.interp(z, zs, H); Gz = np.interp(z, zs, G); Hpz = np.interp(z, zs, Hp); Gpz = np.interp(z, zs, Gp)
            P = Hz - r; Q = z + Gz - r
            return (P * Hpz + a * Q * Gpz) / (P + a * Q)
        r = np.full(NZ, np.nan)
        sgn = np.sign(Delta); cross = np.where(sgn[:-1] * sgn[1:] <= 0)[0]
        if len(cross):
            i = cross[0]; m0 = zs[i] - Delta[i] * (zs[i + 1] - zs[i]) / (Delta[i + 1] - Delta[i]); H0 = np.interp(m0, zs, H)
            kind = 'through-zero'
            for side in (+1, -1):
                idx = np.where(zs > m0 + 1e-9)[0] if side > 0 else np.where(zs < m0 - 1e-9)[0][::-1]
                if len(idx) == 0:
                    continue
                j = idx[0]; jc = min(max(j, 6), NZ - 7); c = Gp[jc] + u_plus(Dl[jc], a); dlt = min(1e-3, abs(zs[j] - m0) / 2)
                zprev = m0 + side * dlt; rprev = H0 + c * side * dlt
                sol = solve_ivp(lambda z, y: [rhs(z, y[0])], (zprev, zs[idx[-1]]), [rprev], method='Radau', t_eval=zs[idx], rtol=1e-9, atol=1e-11)
                if sol.status == 0 and sol.y.shape[1] == len(idx):
                    r[idx] = sol.y[0]
                else:
                    r[idx[:sol.y.shape[1]]] = sol.y[0]
            r[np.abs(zs - m0) <= 1e-9] = H0
            r = np.where(np.isnan(r), np.interp(zs, zs[~np.isnan(r)], r[~np.isnan(r)]), r)
        else:
            kind = 'anchored-lo' if Delta[0] > 0 else 'anchored-hi'
            j0 = 0 if Delta[0] > 0 else NZ - 1; dr = (1 if Delta[0] > 0 else -1) * 1e-4
            z, rr = zs[j0], rFI[j0]

            def frhs(rr, z):
                Hz = np.interp(z, zs, H); Gz = np.interp(z, zs, G); Hpz = np.interp(z, zs, Hp); Gpz = np.interp(z, zs, Gp)
                P = Hz - rr; Q = z + Gz - rr
                return (P + a * Q) / (P * Hpz + a * Q * Gpz)
            zend = zs[-1] if dr > 0 else zs[0]
            ev = lambda rr, y: y[0] - zend; ev.terminal = True
            span = 10 * (np.abs(rFI).max() + np.abs(H).max() + 1)
            sol = solve_ivp(lambda rr, y: [frhs(rr, y[0])], (rr + dr, rr + np.sign(dr) * span), [z], method='Radau', events=ev, dense_output=True, rtol=1e-9, atol=1e-11)
            rend = sol.t[-1]; rg = np.linspace(rr + dr, rend, 20001); zg = sol.sol(rg)[0]
            pz, pr = np.array([(z, rr)] + list(zip(zg, rg))).T
            o = np.argsort(pz); r = np.interp(zs, pz[o], pr[o])
        rp = np.gradient(r, zs)
        back = float(np.sum(self.fz[1:-1] * (rp[1:-1] <= Hp[1:-1])))
        return dict(r=r, H=H, G=G, Hp=Hp, Gp=Gp, Dl=Dl, Pt=Pt, Xt=Xt, kind=kind, back=back)

    # ---- floor-regime expected rate
    def floor_regime(self, p, st, mode, phi):
        zs, fz, a = self.zs, self.fz, self.a
        r, H, G = st['r'], st['H'], st['G']
        Iu = p + float(fz @ r)
        if mode == 'freeze':
            return dict(Ic=0.0, Iu=Iu, share=np.nan, J=np.nan, poolA=False)
        rf = -phi - p                       # floor in units of r
        desired = r
        below = desired < rf
        if not below.any():
            return dict(Ic=Iu, Iu=Iu, share=0.0, J=np.nan, poolA=(mode == 'poolA'))
        if below.all():
            return dict(Ic=-phi, Iu=Iu, share=1.0, J=np.nan, poolA=(mode == 'poolA'))
        kf = np.where(~below)[0][0]          # first type whose desired rate is above the floor
        rate_max = np.maximum(desired, rf)
        if mode == 'max':
            share = float(fz[below].sum())
            Fp = np.cumsum(fz); w = fz[:kf]
            Hpool = (w @ H[:kf]) / w.sum()
            J = float(H[kf] - Hpool)        # liftoff jump in pi/kappa: rate continuous, belief jumps from the pool mean to z_f
            return dict(Ic=p + float(fz @ rate_max), Iu=Iu, share=share, J=J, poolA=False)
        # poolA: pool [lo, z_k] at the floor; boundary type z_k indifferent to its own rate r(z_k)
        cw = np.cumsum(fz); cH = np.cumsum(fz * H); cG = np.cumsum(fz * G)
        ks = np.arange(kf, self.NZ - 1)
        Hb = cH[ks] / cw[ks]; Gb = cG[ks] / cw[ks]
        diffs = ((Hb - rf) ** 2 + a * (zs[ks] + Gb - rf) ** 2) - ((H[ks] - r[ks]) ** 2 + a * (zs[ks] + G[ks] - r[ks]) ** 2)
        sc = np.where(diffs[:-1] * diffs[1:] <= 0)[0]
        if len(sc) == 0:
            out = self.floor_regime(p, st, 'max', phi); out['poolA'] = False; return out
        k = kf + sc[0]; t = diffs[sc[0]] / (diffs[sc[0]] - diffs[sc[0] + 1]); kk = k + (1 if t > 0.5 else 0)
        pool = np.arange(self.NZ) <= kk
        rate = np.where(pool, rf, r)
        Hb = cH[kk] / cw[kk]
        J = float((H[kk + 1] - r[kk + 1]) - (Hb - rf))
        return dict(Ic=p + float(fz @ rate), Iu=Iu, share=float(fz[pool].sum()), J=J, poolA=True)


M_ = None


def _work(args):
    i, Pi, Xf, mode, phi = args
    m = M_; p = m.ps[i]
    st = m.stage(p, Pi, Xf)
    fr = m.floor_regime(p, st, mode, phi)
    Xu = float(m.fz @ (st['G'] - st['r'])); Piu = m.kap * float(m.fz @ (st['H'] - st['r']))
    inner = slice(3, m.NZ - 3)
    return dict(i=i, Xu=Xu, Piu=Piu, kind=st['kind'], back=st['back'], Gp_min=float(st['Gp'][inner].min()),
                Dl_min=float(st['Dl'][inner].min()), Dl_max=float(st['Dl'][inner].max()), **fr)


def linear_zero(m, q):
    s, rho, kap, sig, a = m.s, m.rho, m.kap, m.sig, m.a

    def Gfun(D):
        u = u_plus(D, a); psi = kap * (D / s - 1) / (beta * rho); R = (D - u) / (D - 1); X = (1 - u) * beta * rho * psi / (kap * (D - 1))
        return psi * (1 - q * rho) - ((1 - q * rho) * (q * kap * (1 + sig * rho * psi) + q * beta * rho * psi + (1 - q) * beta * rho * psi * R) + q * kap * rho * (q * (1 + sig * rho * psi) + (1 - q) * X))
    if q == 0:
        return s, 0.0, 0.0
    Ds = np.linspace(s + 1e-6, 1 - 1e-6, 20000); g = np.array([Gfun(D) for D in Ds]); k = np.where(g[:-1] * g[1:] <= 0)[0]
    if len(k) == 0:
        return np.nan, 0.0, 0.0
    D0 = Ds[k[0]]; psi0 = kap * (D0 / s - 1) / (beta * rho); chi0 = psi0 * (1 - beta * rho) / kap
    return D0, psi0, chi0


def solve(n1, n2, rho, kap, sig, a, q, mode, phi, WNEW=0.7, TOL=float(os.environ.get('TOL', '1e-8')), maxit=int(os.environ.get('MAXIT', '250')), init=None, grid=None, verbose=True):
    global M_
    from multiprocessing import Pool
    m = Model(n1, n2, rho, kap, sig, a, grid); M_ = m
    D0, psi0, chi0 = linear_zero(m, q)
    if init is None:
        Pi = psi0 * m.ps; Xf = chi0 * m.ps
    else:
        Pi = np.interp(m.ps, init['ps'], init['Pi']); Xf = np.interp(m.ps, init['ps'], init['X'])
    pool = Pool(int(os.environ.get('NPROC', '4')))
    t0 = time.time(); err = np.inf
    for it in range(maxit):
        res = pool.map(_work, [(i, Pi, Xf, mode, phi) for i in range(m.NP)])
        res.sort(key=lambda d: d['i'])
        Xu = np.array([d['Xu'] for d in res]); Piu = np.array([d['Piu'] for d in res])
        Iu = np.array([d['Iu'] for d in res]); Ic = np.array([d['Ic'] for d in res])
        Xc = Xu + (Iu - Ic); Pic = Piu + m.kap * (Iu - Ic)
        Pin = (1 - q) * Piu + q * Pic; Xn = (1 - q) * Xu + q * Xc
        err = max(np.abs(Pin - Pi).max(), np.abs(Xn - Xf).max())
        Pi = (1 - WNEW) * Pi + WNEW * Pin; Xf = (1 - WNEW) * Xf + WNEW * Xn
        if verbose and (it % 5 == 0 or err < TOL):
            print('it %d err %.2e  (%.0fs)' % (it, err, time.time() - t0), flush=True)
        if err < TOL:
            break
    pool.close()
    out = dict(params=dict(n1=n1, n2=n2, s=m.s, rho=rho, kappa=kap, sigma=sig, a=a, q=q, mode=mode, phi=phi, beta=beta,
                           grid=[m.NP, m.NZ, m.NE]),
               err=float(err), iters=it, linear_zero=dict(D=D0, psi=psi0, chi=chi0), Pbar=m.Pbar,
               ps=m.ps.tolist(), Pi=Pi.tolist(), X=Xf.tolist(), Iu=Iu.tolist(), Ic=Ic.tolist(),
               per_prior=[{k: v for k, v in d.items() if k not in ('i',)} for d in res])
    return out


if __name__ == '__main__':
    n1, n2 = int(sys.argv[1]), int(sys.argv[2]); rho, kap, sig, a, q = map(float, sys.argv[3:8]); mode = sys.argv[8]; phi = float(sys.argv[9])
    tag = sys.argv[10] if len(sys.argv) > 10 else ''
    initf = os.environ.get('INIT')
    init = json.load(open(initf)) if initf else None
    out = solve(n1, n2, rho, kap, sig, a, q, mode, phi, init=init)
    os.makedirs(os.path.join(HERE, 'out'), exist_ok=True)
    fn = os.path.join(HERE, 'out', 'sol_%d_%d_%g_%g_%s_%g%s.json' % (n1, n2, rho, q, mode, phi, tag))
    json.dump(out, open(fn, 'w'))
    print('wrote', fn, 'err', out['err'], 'iters', out['iters'])
