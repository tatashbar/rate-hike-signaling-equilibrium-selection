"""Interval certificate (mpmath.iv) for Corollary cor:topgap(b) at rho=1/2, a=4, D=17/24, C=55/432.
One-pool profile of Proposition topgap, any prior, in units of the pool belief y=1: c_+ ray up to x1, pool [x1, x2]
(0 < x1 < 1 < x2) at rate r_p, separated play above from w_b (upper root).  Closed forms used (exact algebra):
  disc/4 = q(x1) = alpha x1^2 + 2aD x1 - aD^2,  alpha = (1+a)K - a,  K = a(1-u_+)            (pool rate exists iff q >= 0)
  r_p = (B + aC + a x1 + sqrt(q))/(1+a),  w_p = r_p - C
  g = beta (x2 - a w_p/beta)^2 + a w_p^2 - a^2 w_p^2/beta + (B - r_p)^2,  beta = a(1 - (1-D)^2/(1+a))
  s = sqrt(g/(1+a)),  w_b = u0 x2 + s,  r_b = (u0 + C) x2 + s,  v_b = u0 + s/x2
  delta_b = B - r'(z2+) = (D/(1+a)) (a - (u0 - D) x2/s)      [P + aQ = -(1+a)s]
So delta_b <= T  iff  s <= t* x2,  t* = (u0 - D)/(a - (1+a)T/D).
D1 cap (Prop topgap): D1 needs r_b <= R(x1) = max(rbar, rhat, rtil).
Claim certified: every IC profile with r_b <= R(x1) has delta_b <= T.  Boxes in [x1lo, 1] x [1, X] are closed by
(i) q < 0 or IC failure (w_p < u_+ x1, g < 0, w_b < w_p) on the whole box (where the sign of q or g is
undetermined, it is clipped at 0, since only points with q, g >= 0 are profiles), (ii) r_b > R on the box, (iii) s <= t* x2 on the box.
Beyond X: g' = 2 beta x2 - 2a w_p >= 0 at X (so r_b increases in x2) and r_b(x1, X) > R(x1) for all x1.
Below x1lo: q < 0 (no pool rate)."""
import mpmath as mp, sys, json, time
iv = mp.iv; iv.dps = 30
D = iv.mpf(17) / 24; C = iv.mpf(55) / 432; a = iv.mpf(4); B = D + C
S = iv.sqrt(a * (a + 4 * D * (1 - D))); up = ((2 * D + a) + S) / (2 * (1 + a)); u0 = (D + a) / (1 + a)
c = up + C; K = a * (1 - up); kap = B * B + a * C * C
alpha = (1 + a) * K - a; beta = a * (1 - (1 - D)**2 / (1 + a))
def pos(x): return x.a > 0
def neg(x): return x.b < 0
def imax(*xs): return iv.mpf([max(x.a for x in xs), max(x.b for x in xs)])
def q_of(x1): return alpha * (x1 + a * D / alpha)**2 - a * D * D - (a * D)**2 / alpha
def x1part(x1):
    q = q_of(x1)
    if neg(q): return 'noq'
    if not pos(q): q = iv.mpf([0, q.b])          # points with q < 0 have no pool rate: clip
    rp = (B + a * C + a * x1 + iv.sqrt(q)) / (1 + a); wp = rp - C
    if neg(wp - up * x1): return 'ic1'          # undetermined sign: keep the box (bounds cover IC points too)
    R = imax(wp + C * imax(iv.mpf(1), (2 * wp - D) / D), x1 * (2 * C * (up - D) + D * c) / D, (kap * wp - a * C * C * x1) / (B * D))
    return rp, wp, R
def x2part(rp, wp, x2):
    g = beta * (x2 - a * wp / beta)**2 + a * wp * wp - a * a * wp * wp / beta + (B - rp)**2
    if neg(g): return 'g'
    if not pos(g): g = iv.mpf([0, g.b])          # IC needs g >= 0: clip
    s = iv.sqrt(g / (1 + a)); wb = u0 * x2 + s
    if neg(wb - wp): return 'ic2'
    return g, s, (u0 + C) * x2 + s
def evalbox(x1, x2, tstar):
    r = x1part(x1)
    if r in ('noq', 'ic1'): return 'closed'
    if isinstance(r, str): return r
    rp, wp, R = r
    r2 = x2part(rp, wp, x2)
    if r2 in ('g', 'ic2'): return 'closed'
    if isinstance(r2, str): return r2
    g, s, rb = r2
    if pos(rb - R): return 'closed'
    if (s - tstar * x2).b <= 0: return 'closed'
    return 'open'
def split1(lo, hi, test, depth=0, maxd=40):
    """bisect [lo,hi] until test(box) returns True on every piece; returns (ok, bad piece)"""
    st = [(lo, hi, 0)]
    while st:
        l, h, d = st.pop(); t = test(iv.mpf([l, h]))
        if t is True: continue
        if d >= maxd: return False, (l, h, t)
        m = (l + h) / 2; st += [(l, m, d + 1), (m, h, d + 1)]
    return True, None
if __name__ == '__main__':
    T = mp.mpf(sys.argv[1]); X = mp.mpf(sys.argv[2]); x1lo = mp.mpf(sys.argv[3]); maxboxes = int(sys.argv[4])
    Ti = iv.mpf(T); tstar = (u0 - D) / (a - (1 + a) * Ti / D)
    t0 = time.time(); out = dict(T=str(T), X=str(X), x1lo=str(x1lo))
    # below x1lo: q < 0
    out['below_x1lo_no_pool'] = split1(mp.mpf(0), x1lo, lambda x: neg(q_of(x)))[0]
    # tail beyond X
    def tail(x1):
        r = x1part(x1)
        if r in ('noq', 'ic1'): return True
        if isinstance(r, str): return r
        rp, wp, R = r; x2 = iv.mpf(X)
        if not pos(2 * beta * x2 - 2 * a * wp): return 'gp'
        r2 = x2part(rp, wp, x2)
        if r2 in ('g', 'ic2'): return 'tail-ic?'   # would need separate argument; flag
        if isinstance(r2, str): return r2
        return True if pos(r2[2] - R) else 'cap'
    ok, bad = split1(x1lo, mp.mpf(1), tail, maxd=30); out['tail_beyond_X'] = ok; out['tail_bad'] = str(bad)
    stack = [(x1lo, mp.mpf(1), mp.mpf(1), X, 0)]; nb = 0; closed = 0; worst = None; complete = True
    while stack:
        a1, b1, a2, b2, d = stack.pop(); nb += 1
        if nb > maxboxes: complete = False; worst = 'box limit'; break
        res = evalbox(iv.mpf([a1, b1]), iv.mpf([a2, b2]), tstar)
        if res == 'closed': closed += 1; continue
        if d >= 80: complete = False; worst = (str(a1), str(b1), str(a2), str(b2), res); break
        if (b1 - a1) > (b2 - a2):
            m = (a1 + b1) / 2; stack += [(a1, m, a2, b2, d + 1), (m, b1, a2, b2, d + 1)]
        else:
            m = (a2 + b2) / 2; stack += [(a1, b1, a2, m, d + 1), (a1, b1, m, b2, d + 1)]
    out.update(boxes=nb, closed=closed, complete=complete, stuck=str(worst), secs=round(time.time() - t0, 1),
               certified=complete and out['tail_beyond_X'] and out['below_x1lo_no_pool'])
    print(json.dumps(out)); json.dump(out, open(f'cert_cap_anyprior_T{sys.argv[1]}.json', 'w'), indent=1)
