"""Interval certificate for the uniform-prior one-pool profile (family A) at rho=1/2, a=4, D=17/24, type range [-1,1].

Profile at pool centre y and relative half-width h (pool [z1,z2] = [y(1-h), y(1+h)], belief y = midpoint under the
uniform prior): conventional play w=u z on [-1,z1]; one pool at net rate w_p (z1 indifferent); a separating branch from
z2 to 1 solving local IC, w' = D(Dz-w)/((D+a)z-(1+a)w), started at w_b (z2 indifferent).  In v=w/z, t=ln z the ODE is
separable and z(v) = z2 exp(al ln((v-u-)/(v_b-u-)) + be ln((v-u+)/(v_b-u+))).

Certified for every h in each box (interval h), with mpmath.iv (dps 50) for the profile and the branch, and outward-
rounded float intervals (one ulp after every +,-,*,/,sqrt, all correctly rounded in IEEE 754) for the D1 search:
 IC:   w_p > u z1, w_b > w_p, v_b > u+ > u0 > D  (net rate nondecreasing, branch regular, w' = f(v) > 0) [concavity lemma]
 BF:   v_b > 1: along [z2, z(v=1)] the rate rises and inflation P = Dz - w rises (P' = D - f(v) > 0 iff v > 1)
 above: mu_1(u+ + C) > 1 and u0 < u+  (Lemma ends with r(1) >= u+ + C > rFI(1) = u0 + C)
 below: conventional at -1 (Lemma BF + Lemma ends)
 gaps (c z1, r_p) and (r_p, r_b): for every rate box, R <= 1 and max_z g_z(m) < 0 for all m in an enclosure of z_R
   (Lemma witness).  Every real type is covered: conv boxes on [-1, z1hi], pool boxes on [z1lo, z2hi], branch boxes in
   ln(v-u+) on [ln q_lo, ln q_b,hi] with z(q_lo) >= 1 certified.  Extra (fictitious) types only make the test harder.
Usage: python3 cert_uniform.py y_num/y_den h_lo h_hi n_hboxes
"""
import sys, json, time, numpy as np
from fractions import Fraction as Fr
from mpmath import iv, mpf, mp
from multiprocessing import Pool
iv.dps = 50; mp.dps = 50
INF = np.inf
dn = lambda x: np.nextafter(x, -INF); upr = lambda x: np.nextafter(x, INF)

def F(x):                      # mpmath iv -> outward float interval
    return (dn(float(x.a)), upr(float(x.b)))
def ivq(fr):                   # exact rational -> enclosing iv interval
    fr = Fr(fr); return iv.mpf(fr.numerator)/fr.denominator
# float interval ops on (lo, hi) arrays
def ia(x, y): return (dn(x[0]+y[0]), upr(x[1]+y[1]))
def isb(x, y): return (dn(x[0]-y[1]), upr(x[1]-y[0]))
def im(x, y):
    p = (x[0]*y[0], x[0]*y[1], x[1]*y[0], x[1]*y[1])
    return (dn(np.minimum(np.minimum(p[0], p[1]), np.minimum(p[2], p[3]))), upr(np.maximum(np.maximum(p[0], p[1]), np.maximum(p[2], p[3]))))
def isq(x):
    lo, hi = x; a2, b2 = lo*lo, hi*hi
    L = np.where(lo >= 0, a2, np.where(hi <= 0, b2, 0.0)); H = np.maximum(a2, b2)
    return (np.where((lo >= 0) | (hi <= 0), dn(L), 0.0), upr(H))
def isqrt_hi(x): return upr(np.sqrt(np.maximum(x[1], 0.0)))
def isqrt_lo(x): return dn(np.sqrt(x[0]))          # only where x[0] >= 0

class Dl:
    """first-order dual number with iv parts (value, d/dh), for the mean-value (centred) form in h."""
    def __init__(s, v, d): s.v, s.d = v, d
    @staticmethod
    def c(x): return x if isinstance(x, Dl) else Dl(x, iv.mpf(0))
    def __add__(s, o): o = Dl.c(o); return Dl(s.v+o.v, s.d+o.d)
    __radd__ = __add__
    def __sub__(s, o): o = Dl.c(o); return Dl(s.v-o.v, s.d-o.d)
    def __rsub__(s, o): return Dl.c(o)-s
    def __mul__(s, o): o = Dl.c(o); return Dl(s.v*o.v, s.d*o.v+s.v*o.d)
    __rmul__ = __mul__
    def __truediv__(s, o): o = Dl.c(o); return Dl(s.v/o.v, (s.d*o.v-s.v*o.d)/(o.v*o.v))
    def __rtruediv__(s, o): return Dl.c(o)/s
    def __neg__(s): return Dl(-s.v, -s.d)
    def __pow__(s, n): assert n == 2; return s*s
def dsqrt(x):
    if isinstance(x, Dl): r = iv.sqrt(x.v); return Dl(r, x.d/(2*r))
    return iv.sqrt(x)

def constants():
    half, beta, kap_, sig, rho, a = ivq('1/2'), ivq('99/100'), ivq('1/10'), iv.mpf(1), ivq('1/2'), iv.mpf(4)
    D = ivq('17/24'); psi = kap_*(D/half-1)/(beta*rho); chi = psi*(1-beta*rho)/kap_; C = half*rho*(chi+sig*psi); B = D+C
    sq = iv.sqrt(a*(a+4*D*(1-D))); um = ((2*D+a)-sq)/(2*(1+a)); up = ((2*D+a)+sq)/(2*(1+a)); u0 = (D+a)/(1+a)
    c = up+C; K = a*(1-up); kap = B*B+a*C*C
    al = ((D+a)-(1+a)*um)/((1+a)*(um-up)); be = ((D+a)-(1+a)*up)/((1+a)*(up-um))
    return dict(D=D, C=C, B=B, a=a, um=um, up=up, u0=u0, c=c, K=K, kap=kap, al=al, be=be)

def core(Q, y, h):
    D, C, a, K, u0 = Q['D'], Q['C'], Q['a'], Q['K'], Q['u0']
    if isinstance(h, Dl): D, C, a, K, u0, y = (Dl.c(x) for x in (D, C, a, K, u0, y))
    z1, z2 = y*(1-h), y*(1+h)
    A1 = -2*(D*y+a*z1); A0 = (D*y)**2+a*z1**2-K*z1**2
    wp = (-A1+dsqrt(A1*A1-4*(1+a)*A0))/(2*(1+a)); rp = wp+C*y
    U2 = (D*y-wp)**2+a*(z2-wp)**2
    gg = U2-((D-u0)*z2)**2-a*((1-u0)*z2)**2
    wb = u0*z2+dsqrt(gg/(1+a)); vb = wb/z2; rb = wb+C*z2
    return dict(z1=z1, z2=z2, wp=wp, rp=rp, U2=U2, wb=wb, vb=vb, rb=rb)

def profile(y, hlo, hhi):
    """All profile quantities as iv intervals over h in [hlo, hhi]: the naive enclosure intersected with the
    mean-value form f(h_mid) + f'(H)(H - h_mid)."""
    Q = constants(); y = ivq(y)
    H = iv.mpf([ivq(hlo).a, ivq(hhi).b]); hm = ivq((Fr(hlo)+Fr(hhi))/2)
    naive = core(Q, y, H); mid = core(Q, y, hm); der = core(Q, y, Dl(H, iv.mpf(1)))
    P = dict(Q); P.update(h=H, y=y)
    for k in naive:
        mv = mid[k]+der[k].d*(H-hm); nv = naive[k]
        lo, hi = max(mv.a, nv.a), min(mv.b, nv.b)
        assert lo <= hi
        P[k] = iv.mpf([lo, hi])
    return P

def zofq(P, q):                # branch type at v = u+ + q (q may be an interval)
    v = P['up']+q
    return P['z2']*iv.exp(P['al']*iv.log((v-P['um'])/(P['vb']-P['um'])) + P['be']*(iv.log(q)-iv.log(P['vb']-P['up'])))

def checks(P):
    """IC, branch regularity, backfire, ends.  Returns dict of lower bounds that must be > 0."""
    up, u0, D, C, B, a, kap = P['up'], P['u0'], P['D'], P['C'], P['B'], P['a'], P['kap']
    out = {}
    out['wp - u z1'] = P['wp']-up*P['z1']
    out['wb - wp'] = P['wb']-P['wp']
    out['vb - u+'] = P['vb']-up
    out['u+ - u0'] = up-u0
    out['u0 - D'] = u0-D
    out['-alpha'] = -P['al']; out['-beta'] = -P['be']
    out['vb - 1 (backfire at z2+)'] = P['vb']-1
    out['mu_1(u+ + C) - 1'] = ((B+a*C)*(up+C)-a*C)/kap-1
    # r'(z2+) = f(v_b) + C < B is equivalent to v_b > 1 when v_b > u0 (f(v) < D iff a v > a), so no separate check
    return out

def branch_boxes(P, nb):
    """Branch type boxes: returns q_lo, and float arrays (zlo,zhi,Ulo,Uhi), plus z(q_lo) lower bound."""
    # q_end at the box centre (float), then q_lo = q_end/2 with z(q_lo) >= 1 certified
    zf = lambda q: float(zofq(P, iv.mpf(q)).mid)
    lo, hi = mpf('1e-40'), mpf(P['vb'].a - P['up'].b)
    for _ in range(300):
        md = (lo*hi)**0.5
        if zf(md) > 1: lo = md
        else: hi = md
    qlo = lo/2; zq = zofq(P, iv.mpf(qlo))
    tq = iv.log(iv.mpf(qlo)); tb = iv.log(P['vb']-P['up'])
    t0, t1 = mpf(tq.a), mpf(tb.b)
    tm = t1-4
    edges = [t0+(tm-t0)*k/nb for k in range(nb)] + [tm+(t1-tm)*k/(3*nb) for k in range(3*nb+1)]
    nb = len(edges)-1
    Z = np.empty((nb, 2)); U = np.empty((nb, 2)); W = np.empty((nb, 2))
    D, a = P['D'], P['a']
    for k in range(nb):
        T = iv.mpf([edges[k], edges[k+1]]); q = iv.exp(T); v = P['up']+q
        z = zofq(P, q); w = v*z; u = z*z*((D-v)**2+a*(1-v)**2)
        Z[k] = F(z); U[k] = F(u); W[k] = F(w)
    return qlo, zq, Z, U, W, edges

class TypeSet:
    """Type boxes: arrays zlo,zhi,Ulo,Uhi, kind (0 conv, 1 pool, 2 branch); branch boxes carry t = ln(v-u+) intervals."""
    def __init__(s, zlo, zhi, Ulo, Uhi, kind, tlo=None, thi=None):
        s.zlo, s.zhi, s.Ulo, s.Uhi, s.kind = zlo, zhi, Ulo, Uhi, kind
        s.tlo = np.full(zlo.size, np.nan) if tlo is None else tlo; s.thi = np.full(zlo.size, np.nan) if thi is None else thi

def branch_box(P, ta, tb):
    T = iv.mpf([mpf(ta), mpf(tb)]); q = iv.exp(T); v = P['up']+q
    z = zofq(P, q); u = z*z*((P['D']-v)**2+P['a']*(1-v)**2)
    return F(z), F(u)

def components(lo, hi):
    """connected components of a union of closed intervals (vectorized)."""
    o = np.argsort(lo); lo, hi = lo[o], hi[o]; cm = np.maximum.accumulate(hi)
    start = np.r_[True, lo[1:] > cm[:-1]]; idx = np.nonzero(start)[0]
    ends = np.r_[idx[1:]-1, lo.size-1]
    return [[lo[i], cm[j]] for i, j in zip(idx, ends)]

def make_U(kind, zlo, zhi, G):
    z = (zlo, zhi)
    if kind == 0: u = im(G['K'], isq(z))
    else: u = ia(isq(isb(im(G['D'], G['y']), G['wp'])), im(G['a'], isq(isb(z, G['wp']))))
    return u

def split(ts, idx, G):
    """bisect the boxes in idx (conv/pool in z; branch in t, recomputed with mpmath)."""
    keep = np.ones(ts.zlo.size, bool); keep[idx] = False
    sel = idx[ts.kind[idx] < 2]; br = idx[:0]; keep[idx[ts.kind[idx] == 2]] = True
    mid = 0.5*(ts.zlo[sel]+ts.zhi[sel])
    zl = np.r_[ts.zlo[sel], mid]; zh = np.r_[mid, ts.zhi[sel]]; kd = np.r_[ts.kind[sel], ts.kind[sel]]
    Ul = np.empty(zl.size); Uh = np.empty(zl.size)
    for k in (0, 1):
        m = kd == k
        if m.any():
            u = make_U(k, zl[m], zh[m], G); Ul[m], Uh[m] = u
    tl = np.full(zl.size, np.nan); th = np.full(zl.size, np.nan)
    bz = []; bu = []; btl = []; bth = []
    for i in br:
        a_, b_ = ts.tlo[i], ts.thi[i]; md = 0.5*(a_+b_)
        for (x0, x1) in ((a_, md), (md, b_)):
            (z0, z1_), (u0_, u1_) = branch_box(G['P'], x0, x1); bz.append((z0, z1_)); bu.append((u0_, u1_)); btl.append(x0); bth.append(x1)
    bz = np.array(bz).reshape(-1, 2); bu = np.array(bu).reshape(-1, 2)
    return TypeSet(np.r_[zl, bz[:, 0], ts.zlo[keep]], np.r_[zh, bz[:, 1], ts.zhi[keep]], np.r_[Ul, bu[:, 0], ts.Ulo[keep]],
                   np.r_[Uh, bu[:, 1], ts.Uhi[keep]], np.r_[kd, np.full(len(btl), 2, int), ts.kind[keep]],
                   np.r_[tl, np.array(btl), ts.tlo[keep]], np.r_[th, np.array(bth), ts.thi[keep]])

def subset(ts, idx):
    return TypeSet(ts.zlo[idx], ts.zhi[idx], ts.Ulo[idx], ts.Uhi[idx], ts.kind[idx], ts.tlo[idx], ts.thi[idx])

def e_bounds(ts, r, G):
    """upper bound of the right end mu_z + rho_z over each box (-inf where q<0 throughout); and q upper."""
    z = (ts.zlo, ts.zhi); Uz = (ts.Ulo, ts.Uhi)
    mu = im(isb(im(G['BaC'], r), im(G['aC'], z)), G['ikap'])
    q = im(isb(Uz, im(G['a_ikap'], isq(isb(im(G['D'], r), im(G['B'], z))))), G['ikap'])
    ehi = np.where(q[1] >= 0, upr(mu[1]+isqrt_hi(q)), -INF)
    return ehi, q

def e_lo_point(zs, kind, r, G):
    z = (np.array([zs]), np.array([zs]))
    Uz = make_U(kind, z[0], z[1], G)
    mu = im(isb(im(G['BaC'], r), im(G['aC'], z)), G['ikap'])
    q = im(isb(Uz, im(G['a_ikap'], isq(isb(im(G['D'], r), im(G['B'], z))))), G['ikap'])
    if q[0][0] < 0: return -INF
    return float(dn(mu[0][0]+isqrt_lo(q)[0]))

def g_hi(ts, M, r, G):
    z = (ts.zlo, ts.zhi)
    L = ia(isq(isb(im(G['B'], M), r)), im(G['a'], isq(isb(ia(z, im(G['C'], M)), r))))
    return upr(ts.Uhi - L[0])

def float_argmax(r, G, zgrid, Ugrid):
    mu = (G['BaCf']*r - G['aCf']*zgrid)/G['kapf']; q = (Ugrid - G['af']*(G['Df']*r-G['Bf']*zgrid)**2/G['kapf'])/G['kapf']
    e = np.where(q >= 0, mu+np.sqrt(np.maximum(q, 0)), -INF); i = np.argmax(e); return i, e[i]

def certify_box(args):
    y, hlo, hhi, nr, nconv, npool, nbr = args
    t0 = time.time(); P = profile(y, hlo, hhi); ch = checks(P)
    res = {'h': [str(hlo), str(hhi)], 'checks': {k: float(v.a) for k, v in ch.items()}}
    ok = all(v.a > 0 for v in ch.values())
    qlo, zq, BZ, BU, BW, bedges = branch_boxes(P, nbr)
    res['z(q_lo) lower'] = float(zq.a); ok &= zq.a >= 1
    G = {k: F(P[k]) for k in ('D', 'C', 'B', 'a', 'K', 'y', 'wp', 'up')}
    G['BaC'] = F(P['B']+P['a']*P['C']); G['aC'] = F(P['a']*P['C']); G['ikap'] = F(1/P['kap']); G['a_ikap'] = F(P['a']/P['kap'])
    for k in ('BaC', 'aC'): G[k+'f'] = float((P['B']+P['a']*P['C']).mid) if k == 'BaC' else float((P['a']*P['C']).mid)
    G['kapf'] = float(P['kap'].mid); G['af'] = 4.0; G['Df'] = float(P['D'].mid); G['Bf'] = float(P['B'].mid)
    z1lo, z1hi = F(P['z1']); z2lo, z2hi = F(P['z2'])
    # base type set
    ce = np.linspace(-1.0, z1hi, nconv+1); ce[-1] = z1hi
    pe = np.linspace(z1lo, z2hi, npool+1); pe[0], pe[-1] = z1lo, z2hi
    cu = make_U(0, ce[:-1], ce[1:], G); pu = make_U(1, pe[:-1], pe[1:], G)
    base = TypeSet(np.r_[ce[:-1], pe[:-1], BZ[:, 0]], np.r_[ce[1:], pe[1:], BZ[:, 1]], np.r_[cu[0], pu[0], BU[:, 0]],
                   np.r_[cu[1], pu[1], BU[:, 1]], np.r_[np.zeros(nconv, int), np.ones(npool, int), np.full(BZ.shape[0], 2)],
                   np.r_[np.full(nconv+npool, np.nan), dn(np.array([float(x) for x in bedges[:-1]]))],
                   np.r_[np.full(nconv+npool, np.nan), upr(np.array([float(x) for x in bedges[1:]]))])
    G['P'] = P
    # float grid for picking the witness candidate
    yf, wpf, Kf, Df, af = float(P['y'].mid), float(P['wp'].mid), float(P['K'].mid), G['Df'], 4.0
    z1f, z2f = float(P['z1'].mid), float(P['z2'].mid)
    zg = np.r_[np.linspace(-1, z1f, 20001), np.linspace(z1f, z2f, 2001)]
    Ug = np.r_[Kf*np.linspace(-1, z1f, 20001)**2, (Df*yf-wpf)**2+af*(np.linspace(z1f, z2f, 2001)-wpf)**2]
    kinds_g = np.r_[np.zeros(20001, int), np.ones(2001, int)]
    gaps = {'gap1': (P['c']*P['z1'], P['rp']), 'gap2': (P['rp'], P['rb'])}
    for name, (r0, r1) in gaps.items():
        worst_g = -INF; maxR = -INF; Mlo, Mhi = INF, -INF; nboxes = 0; fails = []; ncomp = 0
        stack = [(k/nr, (k+1)/nr) for k in range(nr)]
        while stack:
            ta, tb = stack.pop()
            rI = r0+(r1-r0)*iv.mpf([mpf(ta), mpf(tb)]); r = F(rI); r = (np.array([r[0]]), np.array([r[1]]))
            rm = 0.5*(r[0][0]+r[1][0])
            i, _ = float_argmax(rm, G, zg, Ug)
            zs, kd = zg[i], kinds_g[i]
            # the candidate must be a real type of its piece for every h in the box
            if kd == 0: zs = min(zs, float(dn(z1lo)))
            else: zs = min(max(zs, float(upr(z1hi))), float(dn(z2lo)))
            Rlo = e_lo_point(zs, kd, r, G)
            for zc, kc in ((float(dn(z1lo)), 0), (float(upr(z1hi)), 1), (float(dn(z2lo)), 1)):
                Rlo = max(Rlo, e_lo_point(zc, kc, r, G))
            ts = base; okbox = Rlo > -INF
            for it in range(14):
                if not okbox: break
                ehi, q = e_bounds(ts, r, G)
                surv = np.nonzero(ehi >= Rlo)[0]
                if surv.size == 0: okbox = False; break
                comps = components(ts.zlo[surv], ts.zhi[surv])
                if max(b-a_ for a_, b in comps) < 2e-4 and len(comps) == 1: break
                ts = subset(ts, surv)              # eliminated boxes cannot hold z_R at any rate of this box
                sp = np.nonzero(((ts.zhi-ts.zlo) > 1e-9) & (ts.kind < 2))[0]
                if sp.size == 0 or it == 13: break
                ts = split(ts, sp, G)
            if okbox:
                ehi, q = e_bounds(ts, r, G); surv = ehi >= Rlo; Rhi = ehi[surv].max()
                comps = components(ts.zlo[surv], ts.zhi[surv]); okg = Rhi <= 1.0; gmax = -INF
                for (ml, mh) in comps:
                    if not okg: break
                    M = (np.array([ml]), np.array([mh])); gts = base; okc = False
                    for it in range(10):
                        gh = g_hi(gts, M, r, G); bad = np.nonzero(gh >= 0)[0]
                        good = gh < 0
                        if good.any(): gmax = max(gmax, float(gh[good].max()))
                        if bad.size == 0: okc = True; break
                        if np.any(gts.kind[bad] == 2): break
                        gts = split(subset(gts, bad), np.arange(bad.size), G)   # certified boxes are done
                    okg &= okc
                if okg:
                    nboxes += 1; maxR = max(maxR, Rhi); worst_g = max(worst_g, gmax)
                    Mlo, Mhi = min(Mlo, comps[0][0]), max(Mhi, comps[-1][1]); ncomp = max(ncomp, len(comps)); continue
            if tb-ta > 1e-7 and nboxes < 3000: md = 0.5*(ta+tb); stack += [(ta, md), (md, tb)]
            else: fails.append((ta, tb)); ok = False; stack = []
        res[name] = {'r range': [float(F(r0)[0]), float(F(r1)[1])], 'boxes': nboxes, 'R upper': maxR,
                     'max g upper': worst_g, 'z_R enclosure': [Mlo, Mhi], 'max components': ncomp, 'fails': fails[:5], 'nfail': len(fails)}
    # backfire stretch
    z_v1 = zofq(P, 1-P['up'])
    res['backfire stretch end z(v=1)'] = [float(z_v1.a), float(z_v1.b)]
    res['z2'] = [float(P['z2'].a), float(P['z2'].b)]
    res['lower jump dP'] = [float(x) for x in F(P['D']*(P['y']-P['z1'])-(P['wp']-P['up']*P['z1']))]
    res['ok'] = bool(ok); res['secs'] = round(time.time()-t0, 1)
    return res

if __name__ == '__main__':
    y = sys.argv[1] if len(sys.argv) > 1 else '1/5'
    hlo, hhi, nb = Fr(sys.argv[2]), Fr(sys.argv[3]), int(sys.argv[4])
    nr = int(sys.argv[5]) if len(sys.argv) > 5 else 200
    edges = [hlo+(hhi-hlo)*k/nb for k in range(nb+1)]
    jobs = [(y, edges[k], edges[k+1], nr, 12000, 400, 1500) for k in range(nb)]
    out = []
    with Pool(4) as pool:
        for r in pool.imap_unordered(certify_box, jobs):
            out.append(r); print(json.dumps(r), flush=True)
    out.sort(key=lambda r: Fr(r['h'][0]))
    tag = sys.argv[6] if len(sys.argv) > 6 else 'run'
    json.dump(out, open(f'cert_uniform_{tag}.json', 'w'), indent=1)
    print('ALL OK' if all(r['ok'] for r in out) else 'NOT ALL OK')
