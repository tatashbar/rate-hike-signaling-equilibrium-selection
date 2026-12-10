# Problem 10: iterated D1 for two-pool profiles of the linear stage game with D > 1, C > 0, uniform prior
# on I = [-1, 1]. Own implementation from the definitions of the supplement (Lemmas S5, S6; the definition
# of iterated D1 in the proof of Proposition 5):
#   Theta_0 = I; M_k = conv(cl Theta_{k-1}); round k deletes z in Theta_{k-1} if W_z cap M_k is empty or
#   W_z cap M_k is contained in S_z' for some z' != z; if a round would delete every type the procedure stops;
#   the rate is deterred if some m in every M_k has g_z(m) <= 0 for all z in I.
# Profile: pool A on [-1, b) at net rate wA with belief mA = (b-1)/2, pool B on [b, 1] at wB = wA + delta with
# belief mB = (b+1)/2, type b indifferent (this fixes wA given delta). Rates rA = wA + C mA, rB = wB + C mB.
# L(r, m, z) = (B m - r)^2 + a (z + C m - r)^2, B = C + D.
# Usage: python -I p10_twopool.py MODE NDRAWS SEED   (MODE = box | above | below | all)
import sys, json, time
import numpy as np

TOL = 1e-11

def profile(D, a, C, b, delta):
    mA, mB = (b - 1) / 2, (b + 1) / 2
    den = 2 * (delta - D + a * delta)
    if abs(den) < 1e-14:
        return None
    wA = ((delta - D) * (D * b - delta) + a * delta * (2 * b - delta)) / den
    wB = wA + delta
    return dict(D=D, a=a, C=C, b=b, delta=delta, mA=mA, mB=mB, wA=wA, wB=wB,
                rA=wA + C * mA, rB=wB + C * mB, B=C + D)

def eq_loss(p, z):
    LA = (p["D"] * p["mA"] - p["wA"]) ** 2 + p["a"] * (z - p["wA"]) ** 2
    LB = (p["D"] * p["mB"] - p["wB"]) ** 2 + p["a"] * (z - p["wB"]) ** 2
    return np.minimum(LA, LB)

def test_rate(p, r, z, U, dom_over_all=True, max_rounds=200):
    """returns (deterred, margin, rounds, hull). margin = min over admissible m of max_z gain (<= 0 if deterred)."""
    B, C, a, D = p["B"], p["C"], p["a"], p["D"]
    kap = B * B + a * C * C
    mu = ((B + a * C) * r - a * C * z) / kap
    rad2 = (U - a * (D * r - B * z) ** 2 / kap) / kap
    has = rad2 >= 0
    rad = np.sqrt(np.where(has, rad2, 0.0))
    Lz, Rz = mu - rad, mu + rad                  # weak-gain interval (if has)
    alive = np.ones(z.size, bool)
    Mlo, Mhi = -1.0, 1.0
    rounds = 0
    while rounds < max_rounds:
        rounds += 1
        l = np.maximum(Lz, Mlo); h = np.minimum(Rz, Mhi)
        nonempty = has & (l <= h + TOL)
        # dominated: exists z' != z with Lz' < l - TOL and Rz' > h + TOL (strict-gain set is the open interval)
        cand = has & (rad > 0) & (alive if not dom_over_all else True)
        Lc = np.where(cand, Lz, np.inf); Rc = np.where(cand, Rz, -np.inf)
        dom = (Lc[None, :] < l[:, None] - TOL) & (Rc[None, :] > h[:, None] + TOL)
        np.fill_diagonal(dom, False)
        deleted = alive & (~nonempty | dom.any(axis=1))
        new_alive = alive & ~deleted
        if not new_alive.any():
            break                                # the round would delete every type: stop
        if (new_alive == alive).all():
            break
        alive = new_alive
        Mlo, Mhi = z[alive].min(), z[alive].max()
    # deterrence: some m in [Mlo, Mhi] with g_z(m) <= 0 for all z, i.e. m outside every open interval
    cands = [Mlo, Mhi]
    inside = has & (rad > 0)
    for arr in (Lz[inside], Rz[inside]):
        cands.extend(arr[(arr >= Mlo) & (arr <= Mhi)].tolist())
    cands = np.unique(np.array(cands))
    # gain of z at m: g = kap*(rad2 - (m - mu)^2)  (Lemma S6)
    g = kap * (rad2[None, :] - (cands[:, None] - mu[None, :]) ** 2)
    worst = g.max(axis=1)
    margin = worst.min()
    return margin <= 1e-9, margin, rounds, (Mlo, Mhi)

def rate_grid(p, R):
    rA, rB = p["rA"], p["rB"]
    lo_, hi_ = min(rA, rB), max(rA, rB)
    gap = hi_ - lo_
    parts = []
    if gap > 0:
        t = np.linspace(0, 1, R + 2)[1:-1]
        parts.append(lo_ + gap * t)
        parts.append(lo_ + gap * np.logspace(-6, -1.5, 12)); parts.append(hi_ - gap * np.logspace(-6, -1.5, 12))
    span = 3.0 * (1 + p["C"] + p["D"])
    parts.append(hi_ + np.logspace(-6, np.log10(span), R // 3))
    parts.append(lo_ - np.logspace(-6, np.log10(span), R // 3))
    return np.concatenate(parts)

def test_profile(p, N=241, R=120, stop_at_first=True, dom_over_all=True):
    z = np.unique(np.concatenate([np.linspace(-1, 1, N), [p["b"], np.nextafter(p["b"], -1)]]))
    U = eq_loss(p, z)
    fails = 0; worst = -np.inf; nr = 0
    for r in rate_grid(p, R):
        ok, margin, rounds, hull = test_rate(p, r, z, U, dom_over_all)
        nr += 1
        worst = max(worst, margin)
        if not ok:
            fails += 1
            if stop_at_first:
                return dict(survives=False, fails=fails, rates=nr, worst=worst, fail_rate=float(r))
    return dict(survives=fails == 0, fails=fails, rates=nr, worst=worst)

def draw(rng, mode):
    while True:
        if mode == "box":          # the box of the open-problems note
            D = rng.uniform(5.2, 6.0); a = rng.uniform(7.0, 11.6); C = rng.uniform(1.8, 2.0)
            delta = 10 ** rng.uniform(-6, -2.2)
        else:
            D = 1 + 10 ** rng.uniform(-2, np.log10(6.0)); a = 10 ** rng.uniform(-1.3, 1.8)
            C = 10 ** rng.uniform(-2, 0.6); delta = 10 ** rng.uniform(-6, 0.5)
        b = rng.uniform(-0.95, 0.95)
        thr = D * (D - 2)
        if mode == "above" and not a > thr: continue
        if mode == "below" and not a < thr: continue
        p = profile(D, a, C, b, delta)
        if p is None: continue
        return p

def worker(args):
    mode, n, seed = args
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        p = draw(rng, mode)
        res = test_profile(p)
        if res["survives"]:
            res2 = test_profile(p, N=481, R=400, stop_at_first=False)
            res["dense"] = res2
        out.append((p, res))
    return out

if __name__ == "__main__":
    from multiprocessing import Pool
    mode = sys.argv[1]; n = int(sys.argv[2]); seed = int(sys.argv[3])
    t0 = time.time()
    with Pool(4) as pool:
        chunks = pool.map(worker, [(mode, n // 4, seed + i) for i in range(4)])
    allr = [x for c in chunks for x in c]
    surv = [(p, r) for p, r in allr if r["survives"]]
    dense = [(p, r) for p, r in surv if r["dense"]["survives"]]
    print("mode=%s draws=%d seed=%d time=%.0fs" % (mode, len(allr), seed, time.time() - t0))
    print("  pass the coarse test: %d ; pass the dense test (481 types, about 1090 rates): %d" % (len(surv), len(dense)))
    for reg, cond in (("a > D(D-2)", lambda p: p["a"] > p["D"] * (p["D"] - 2)), ("a < D(D-2)", lambda p: p["a"] < p["D"] * (p["D"] - 2))):
        tot = sum(1 for p, r in allr if cond(p)); s = sum(1 for p, r in dense if cond(p))
        print("  regime %s: %d draws, %d dense survivors" % (reg, tot, s))
    for p, r in dense[:40]:
        print("  SURVIVOR D=%.4f a=%.4f C=%.4f b=%+.4f delta=%.3e wA=%.5f rA=%.5f rB=%.5f  a/(D(D-2))=%.3f  worst margin=%.3e (rates %d)"
              % (p["D"], p["a"], p["C"], p["b"], p["delta"], p["wA"], p["rA"], p["rB"], p["a"] / (p["D"] * (p["D"] - 2)) if p["D"] != 2 else np.inf, r["dense"]["worst"], r["dense"]["rates"]))
    json.dump([dict(p=p, coarse=dict(r, dense=None), dense=r["dense"]) for p, r in dense], open("p10_survivors_%s_%d.json" % (mode, seed), "w"), default=float)
