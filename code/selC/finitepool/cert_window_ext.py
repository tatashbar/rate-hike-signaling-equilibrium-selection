"""Staged extension of code/selC/finitepool/cert_window.py (the original part is copied unchanged and
runs first).  Interval arithmetic (mpmath.iv, outward rounding), exact rational inputs.

Added, for each of the four cases (grid y = 0.05, 0.1, 0.2 at eps/y = 0.0413, and y = 1/5, eps = 1/125):

 (a) On-path IC.  Prop noselCall proves it by exact algebra (proof, step "On-path IC"): with K = a(1-u),
       L(c z', z', z) - K z^2 = a u (z' - z)^2                      (needs (u-D)^2 = a u (1-u), root eq.)
       H(z) := L(r_p, m_p, z) - K z^2 = a u (z - z1)(z - z2)        (needs w_p = u y and the m_p identity)
     so U = K z^2 off the pool, U = K z^2 + H <= K z^2 on it, and no type gains from another on-path rate.
     We certify the inputs of that algebra: a u > 0, the two coefficient identities (enclosures contain 0;
     they are exact identities given the root equation and the definition of m_p), and, as a second route,
     every hypothesis of Lemma J8(i) in the form that covers pools (w nondecreasing, U continuous,
     U' = 2a(z - w) on each piece).  We also certify IC directly at the pairs of a type grid and an option
     grid that are not degenerate (|H| or |z'-z| bounded away from 0): a spot check, not needed for the proof.
 (b) Gap rates, directly.  The gaps (c z1, r_p) and (r_p, c z2) are covered by closed rate boxes
     (branch and bound).  On each box, with the ACTUAL equilibrium loss U (conventional K z^2 off the pool,
     pool loss on it) and type boxes covering all of I = [-1, 1] (adaptively refined), we certify
       R_up < hi, where R_up is an upper bound of R = max_z (mu_z + rho_z) over all z in I (Lemma witness),
     and we enclose the maximizer z_R in a hull Z_R of candidate type boxes and certify
       max_{z in I} g_z(m) < 0 for every belief m in Z_R (lower bound of L - U, exact piecewise minima),
     so the point mass on z_R is allowed by D1 and D2 (Lemma witness) and deters.  This re-derives the
     gap step of Prop noselCall without using Lemma gapbelief or its closed forms; as a consistency check
     the closed form R = (1+xi) r/c must lie below R_up.
Prints PASS only if every comparison is decided.  Writes cert_window_ext_result.json."""
import time, json
from mpmath import iv, mpf
T0 = time.time()
# ------------------------------------------------------------------ original cert_window.py (verbatim)
iv.dps = 50
F = lambda p, q=1: iv.mpf(p) / iv.mpf(q)
s, beta, kappa, sigma, rho, a = F(1, 2), F(99, 100), F(1, 10), F(1), F(1, 2), F(4)
D = F(17, 24)
psi = kappa * (D / s - 1) / (beta * rho); chi = psi * (1 - beta * rho) / kappa; C = s * rho * (chi + sigma * psi)
B = D + C
u = ((2 * D + a) + iv.sqrt(a * (a + 4 * D * (1 - D)))) / (2 * (1 + a)); c = u + C
den = D**2 + C * ((1 + a) * u - a); th = D**2 * c / (u * den); bq = (1 + a) * u - D - a; xi = 2 * bq * u / den   # b = (1+a)u - D - a, as in the paper
thr = 2 * (1 - u) / (2 - u)
lo, hi = F(-1), F(1)
def lt(x, y): return (x.b < y.a)            # certified x < y
ok_all = True
def chk(name, cond):
    global ok_all
    ok_all &= bool(cond); print(f'  {name:40s} {"ok" if cond else "NOT DECIDED/FAILS"}')
print('C =', C, '\nu+ =', u, '\nthreshold 2(1-u)/(2-u) =', thr)
chk('0 < D < 1', lt(F(0), D) and lt(D, F(1))); chk('C > 0', lt(F(0), C)); chk('b > 0', lt(F(0), bq))
q = (1 + a) * u**2 - (2 * D + a) * u + D**2; chk('u_+ solves the root equation (0 in enclosure)', q.a <= 0 <= q.b)
cases = [('grid y=0.05', F(1, 20), None), ('grid y=0.1', F(1, 10), None), ('grid y=0.2', F(1, 5), None), ('instance', F(1, 5), F(1, 125))]
CASES = []
for name, y, eps in cases:
    Lam = (u - D) * y
    if eps is None:
        eps = F(3, 10) * Lam / iv.sqrt(a * u)    # the scan's eps (fraction 0.3 of the existence bound)
    print(name, 'eps/y =', eps / y)
    b1 = (1 - th) / (1 + th) * y; b2 = D * Lam / (a * u); b3 = Lam / iv.sqrt(a * u); b4 = hi / (1 + xi) - y
    chk(' lo <= 0 < y', lt(F(0), y)); chk(' (1+xi) y < hi', lt((1 + xi) * y, hi))
    chk(' eps < (1-theta)/(1+theta) y', lt(eps, b1)); chk(' eps < D Lambda/(a u)', lt(eps, b2))
    chk(' eps < Lambda/sqrt(a u)', lt(eps, b3)); chk(' eps < hi/(1+xi) - y', lt(eps, b4))
    chk(' eps/y > 2(1-u)/(2-u)  (backfire)', lt(thr, eps / y))
    mp_ = y + (Lam - iv.sqrt(Lam**2 - a * u * eps**2)) / D; rp = u * y + C * mp_
    dP = (D * mp_ - u * y) - (D - u) * (y - eps); dr = rp - c * (y - eps)
    print('   m_p', mp_, ' r_p', rp, '\n   inflation rise at z1', dP, ' rate rise', dr)
    chk(' inflation rise > 0', lt(F(0), dP))
    CASES.append((name, y, eps, mp_, rp))
print('PASS (original hypotheses of Prop noselCall)' if ok_all else 'FAIL (original part)')
ok_orig = ok_all
# ------------------------------------------------------------------ added checks
K = a * (1 - u); kap = B * B + a * C * C; au = a * u
lo_, hi_ = (lambda x: x.a), (lambda x: x.b)
def has0(x): return x.a <= 0 <= x.b
def hull(xs): return iv.mpf([min(x.a for x in xs), max(x.b for x in xs)])
results = {'original_part_pass': bool(ok_orig), 'cases': []}
print('\n=== (a) on-path IC ===')
chk('a u > 0 (leading coefficient of H; conv-vs-conv gap a u (z\'-z)^2)', lt(F(0), au))
chk('(u-D)^2 - a u (1-u) contains 0 (root eq.)', has0((u - D)**2 - a * u * (1 - u)))
chk('(D-u)^2 + a u^2 - a u contains 0  [L(cz\',z\',z)-Kz^2 = au(z\'-z)^2]', has0((D - u)**2 + a * u * u - a * u))
chk('(D-u)^2 + a(1-u)^2 - K contains 0  [conventional loss is K z^2]', has0((D - u)**2 + a * (1 - u)**2 - K))
chk('u > 0 (w = u z increasing off the pool)', lt(F(0), u))
for name, y, eps, mp_, rp in CASES:
    z1, z2 = y - eps, y + eps; wp = u * y; Pp = D * mp_ - wp
    Hc = a * u * u * y * y + Pp * Pp - au * (y * y - eps * eps)     # constant term of H minus a u z1 z2
    H = lambda z: (Pp * Pp + a * (z - wp)**2) - K * z * z
    print(name)
    chk(' w_p = r_p - C m_p equals u y (contains 0)', has0(rp - C * mp_ - wp))
    chk(' H = a u (z-z1)(z-z2): constant-term identity', has0(Hc))
    chk(' U continuous: H(z1), H(z2) contain 0', has0(H(z1)) and has0(H(z2)))
    chk(' w nondecreasing: u z1 < w_p < u z2', lt(u * z1, wp) and lt(wp, u * z2))
    # direct spot check of IC on grids (non-degenerate pairs only)
    NZ = 400; worst = None; npairs = 0
    zs = [lo + (hi - lo) * F(i, NZ) for i in range(NZ + 1)]
    def inpool(z): return lt(z1, z) and lt(z, z2)
    def outpool(z): return lt(z, z1) or lt(z2, z)
    for z in zs + [y]:
        Uz = (K * z * z + H(z)) if inpool(z) else K * z * z
        if not (inpool(z) or outpool(z)): continue
        # deviation to the pool
        if outpool(z):
            d = H(z); npairs += 1; worst = d.a if worst is None else min(worst, d.a)
            if not lt(F(0), d): chk(' direct IC conv type -> pool', False)
        # deviations to conventional options z' (grid), skip z' = z
        for zp in zs:
            if lt(zp, z1) or lt(z2, zp):
                if abs(float((zp - z).mid)) < 1e-12: continue
                d = (D * zp - u * zp)**2 + a * (z - u * zp)**2 - Uz; npairs += 1
                worst = d.a if worst is None else min(worst, d.a)
                if not lt(F(0), d): chk(' direct IC -> conventional option', False)
    chk(f' direct IC spot check on {npairs} pairs (min gain of staying {float(worst):.2e})', worst > 0)
    results['cases'].append({'case': name, 'direct_IC_pairs': npairs, 'direct_IC_min': float(worst)})

print('\n=== (b) gap rates: R < hi and deterrence by the witness belief, with the actual U ===')
iv.dps = 30
def right_end(r, kind, Z, Pp, wp):
    U = K * Z**2 if kind == 'c' else Pp * Pp + a * (Z - wp)**2
    g = U - a * (D * r - B * Z)**2 / kap
    mu = ((B + a * C) * r - a * C * Z) / kap
    if g.b < 0: return None
    up = (mu + iv.sqrt(iv.mpf([max(g.a, 0), g.b]) / kap)).b
    low = (mu + iv.sqrt(g / kap)).a if g.a > 0 else None
    return low, up
def det_lower(r, M, z1, z2, Pp, wp):
    v = r - C * M; E2 = (B * M - r)**2; vals = []
    for (pa, pb) in ((lo, z1), (z2, hi)):            # conventional pieces: L-U = E2 + au z^2 - 2a v z + a v^2
        qf = lambda z: au * z * z - 2 * a * v * z + a * v * v
        vals += [E2 + qf(pa), E2 + qf(pb)]
        zs = v / u
        if zs.a <= pb.b and zs.b >= pa.a: vals.append(E2 - K * v * v / u)
    for z in (z1, z2):                               # pool piece: linear in z
        vals.append(E2 - Pp * Pp + a * (wp - v) * (2 * z - v - wp))
    return min(x.a for x in vals)
def split(Z): m = (Z.a + Z.b) / 2; return iv.mpf([Z.a, m]), iv.mpf([m, Z.b])
for ci, (name, y, eps, mp_, rp) in enumerate(CASES):
    t0 = time.time(); z1, z2 = y - eps, y + eps; wp = u * y; Pp = D * mp_ - wp
    def init_boxes():
        bx = []
        for (pa, pb, kind, n) in ((lo, z1, 'c', 300), (z1, z2, 'p', 20), (z2, hi, 'c', 100)):
            e = [pa.a + (pb.b - pa.a) * mpf(i) / n for i in range(n + 1)]
            e[0] = pa.a; e[-1] = pb.b
            bx += [(kind, iv.mpf([e[i], e[i + 1]])) for i in range(n)]
        return bx
    BOX0 = init_boxes()
    def try_rate_box(Rb):
        boxes = BOX0; Rup_first = None; succ = None
        for it in range(40):
            ev = [(k, Z, right_end(Rb, k, Z, Pp, wp)) for k, Z in boxes]
            ev = [(k, Z, e) for k, Z, e in ev if e is not None]
            if not ev: return dict(ok=True, Rup=None, note='no type gains at any belief')
            best = max((e[0] for k, Z, e in ev if e[0] is not None), default=None)
            keep = [(k, Z, e) for k, Z, e in ev if best is None or e[1] >= best]
            Rup = max(e[1] for k, Z, e in keep)
            if Rup_first is None: Rup_first = Rup
            ZR = hull([Z for k, Z, e in keep])
            if not (Rup < hi.a): return succ or dict(ok=False, why='R_up >= hi', Rup=Rup)
            if best is not None:
                n = 16; d = min(det_lower(Rb, iv.mpf([ZR.a + (ZR.b - ZR.a) * j / n, ZR.a + (ZR.b - ZR.a) * (j + 1) / n]), z1, z2, Pp, wp) for j in range(n))
                if d > 0 and (succ is None or d > succ['det']): succ = dict(ok=True, Rup=Rup, ZR=ZR, det=d, it=it, nkeep=len(keep))
                if succ is not None and it >= succ['it']: return succ   # stop at the first box set that certifies
            if len(keep) > 4000: return succ or dict(ok=False, why='too many candidate type boxes', Rup=Rup, ZR=ZR)
            boxes = []
            for k, Z, e in keep:
                boxes += [(k, Zh) for Zh in split(Z)]
        return succ or dict(ok=False, why='deterrence not decided', Rup=Rup, ZR=ZR)
    rep = {'case': name}
    for gname, (ra, rb_) in (('lower gap (c z1, r_p)', (c * z1, rp)), ('upper gap (r_p, c z2)', (rp, c * z2))):
        la, hb = ra.a, rb_.b; N = 160
        queue = [(la + (hb - la) * mpf(i) / N, la + (hb - la) * mpf(i + 1) / N, 0) for i in range(N)]
        nbox = 0; ok = True; Rmax = None; dmin = None; zr_lo = None; zr_hi = None; cf_ok = True; maxdep = 0
        while queue:
            x0, x1, dep = queue.pop(); Rb = iv.mpf([x0, x1]); nbox += 1
            res = try_rate_box(Rb)
            if res['ok']:
                maxdep = max(maxdep, dep)
                if res['Rup'] is not None:
                    Rmax = res['Rup'] if Rmax is None else max(Rmax, res['Rup'])
                    dmin = res['det'] if dmin is None else min(dmin, res['det'])
                    zr_lo = res['ZR'].a if zr_lo is None else min(zr_lo, res['ZR'].a)
                    zr_hi = res['ZR'].b if zr_hi is None else max(zr_hi, res['ZR'].b)
                    cf = ((1 + xi) * Rb / c)            # closed form of Lemma gapbelief, consistency only
                    cf_ok &= cf.a <= res['Rup']
                continue
            if dep >= 14: ok = False; print('   FAIL', gname, float(x0), float(x1), res.get('why')); break
            xm = (x0 + x1) / 2; queue += [(x0, xm, dep + 1), (xm, x1, dep + 1)]
        chk(f' {name} {gname}: R_up < hi and witness deters on {nbox} rate boxes', ok)
        chk(f' {name} {gname}: closed form (1+xi) r/c <= R_up (consistency)', cf_ok)
        if ok:
            print(f'     max R_up = {float(Rmax):.6f} (margin hi - R_up = {float((1 - Rmax).a):.4f}); z_R in [{float(zr_lo):.6f}, {float(zr_hi):.6f}];'
                  f' min certified loss at the witness belief = {float(dmin):.3e}; max split depth {maxdep}; t={time.time()-t0:.0f}s', flush=True)
        rep[gname] = dict(certified=ok, rate_boxes=nbox, R_up_max=float(Rmax) if Rmax else None,
                          margin_hi_minus_R=float((1 - Rmax).a) if Rmax else None, zR_range=[float(zr_lo), float(zr_hi)] if zr_lo else None,
                          min_deterrence_margin=float(dmin) if dmin else None, max_split_depth=maxdep)
    rep['time_s'] = round(time.time() - t0, 1); results['cases'][ci].update(rep)
results['pass'] = bool(ok_all); results['runtime_s'] = round(time.time() - T0, 1)
json.dump(results, open('cert_window_ext_result.json', 'w'), indent=1)
print('runtime %.0fs' % (time.time() - T0))
print('PASS' if ok_all else 'FAIL')
