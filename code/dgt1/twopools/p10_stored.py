# Problem 10: the six stored uniform-prior two-pool survivors (g-cert/single-pool/bnb/
# uniform_survivors.json, copied to code/run/) tested with our own iterated-D1 engine, generalized to a
# type interval [lo, hi]. Rates: dense in the gap, beyond the pools, and within the net-rate gap delta of
# each pool rate (the windows).
# Usage: python -I p10_stored.py PATH_TO_JSON [NTYPES]
import sys, json
import numpy as np

TOL = 1e-11

def test_rate(B, C, a, r, z, U, lo, hi, dom_over_all=True, max_rounds=300):
    D = B - C
    kap = B * B + a * C * C
    mu = ((B + a * C) * r - a * C * z) / kap
    rad2 = (U - a * (D * r - B * z) ** 2 / kap) / kap
    has = rad2 >= 0
    rad = np.sqrt(np.where(has, rad2, 0.0))
    Lz, Rz = mu - rad, mu + rad
    alive = np.ones(z.size, bool)
    Mlo, Mhi = lo, hi
    for _ in range(max_rounds):
        l = np.maximum(Lz, Mlo); h = np.minimum(Rz, Mhi)
        nonempty = has & (l <= h + TOL)
        cand = has & (rad > 0) & (alive if not dom_over_all else True)
        Lc = np.where(cand, Lz, np.inf); Rc = np.where(cand, Rz, -np.inf)
        dom = (Lc[None, :] < l[:, None] - TOL) & (Rc[None, :] > h[:, None] + TOL)
        np.fill_diagonal(dom, False)
        new_alive = alive & ~(~nonempty | dom.any(axis=1))
        if not new_alive.any() or (new_alive == alive).all():
            break
        alive = new_alive
        Mlo, Mhi = z[alive].min(), z[alive].max()
    cands = [Mlo, Mhi]
    inside = has & (rad > 0)
    for arr in (Lz[inside], Rz[inside]):
        cands.extend(arr[(arr >= Mlo) & (arr <= Mhi)].tolist())
    cands = np.unique(np.array(cands))
    g = kap * (rad2[None, :] - (cands[:, None] - mu[None, :]) ** 2)
    margin = g.max(axis=1).min()
    return margin <= 1e-9, margin, (Mlo, Mhi)

if __name__ == "__main__":
    data = json.load(open(sys.argv[1]))
    N = int(sys.argv[2]) if len(sys.argv) > 2 else 801
    for k, s in enumerate(data):
        B, C, a = s["B"], s["C"], s["a"]; D = B - C
        (rA, mA, lo, b), (rB, mB, b2, hi) = s["pools"]
        wA, wB = rA - C * mA, rB - C * mB
        delta = wB - wA
        z = np.unique(np.concatenate([np.linspace(lo, hi, N), [b], b + (hi - lo) * np.array([-1e-3, -1e-5, 1e-5, 1e-3])]))
        U = np.minimum((D * mA - wA) ** 2 + a * (z - wA) ** 2, (D * mB - wB) ** 2 + a * (z - wB) ** 2)
        ind = (D * mA - wA) ** 2 + a * (b - wA) ** 2 - (D * mB - wB) ** 2 - a * (b - wB) ** 2
        gap = rB - rA
        print("survivor %d: D=%.4f a=%.4f C=%.4f I=[%.3f, %.3f] b=%.4f (relative position %.3f) delta=%.3e a/(D(D-2))=%.3f ; midpoint beliefs: %s ; indifference defect %.1e"
              % (k, D, a, C, lo, hi, b, (b - lo) / (hi - lo), delta, a / (D * (D - 2)),
                 abs(mA - (lo + b) / 2) < 1e-12 and abs(mB - (b + hi) / 2) < 1e-12, ind))
        fam = [("window below rB: rB - delta*[1e-6..1], 300", rB - delta * np.logspace(-6, 0, 300)),
               ("rB - delta*[1..1e4], 200", rB - delta * np.logspace(0, 4, 200)),
               ("window above rA: rA + delta*[1e-6..1], 300", rA + delta * np.logspace(-6, 0, 300)),
               ("rA + delta*[1..1e4], 200", rA + delta * np.logspace(0, 4, 200)),
               ("gap, 3000 equally spaced", rA + gap * np.linspace(0, 1, 3002)[1:-1]),
               ("above rB, 500 log-spaced to 40", rB + np.logspace(-10, np.log10(40), 500)),
               ("below rA, 500 log-spaced to 40", rA - np.logspace(-10, np.log10(40), 500))]
        tot = 0
        for name, rates in fam:
            if "delta" in name or "gap" in name:
                rates = rates[(rates > rA) & (rates < rB)]
            res = [(r,) + test_rate(B, C, a, r, z, U, lo, hi) for r in rates]
            bad = [x for x in res if not x[1]]
            tot += len(bad)
            extra = ""
            if bad:
                extra = " ; not deterred from r = %.9f to %.9f ((rB - r)/delta from %.3g to %.3g ; (r - rA)/delta from %.3g to %.3g), margins %.3g to %.3g" % (
                    min(x[0] for x in bad), max(x[0] for x in bad), min((rB - x[0]) / delta for x in bad), max((rB - x[0]) / delta for x in bad),
                    min((x[0] - rA) / delta for x in bad), max((x[0] - rA) / delta for x in bad), min(x[2] for x in bad), max(x[2] for x in bad))
            print("   %-46s: %4d rates, not deterred at %4d, largest margin %.4g%s" % (name, len(res), len(bad), max(x[2] for x in res), extra))
        # variant: deleting type among types in play
        rates = np.concatenate([rB - delta * np.logspace(-6, 0, 100), rA + delta * np.logspace(-6, 0, 100), rA + gap * np.linspace(0, 1, 602)[1:-1]])
        rates = rates[(rates > rA) & (rates < rB)]
        nb = sum(1 for r in rates if not test_rate(B, C, a, r, z, U, lo, hi, dom_over_all=False)[0])
        print("   variant (deleting type among types in play): %d rates, not deterred at %d" % (rates.size, nb))
        print("   TOTAL not deterred: %d  ->  %s" % (tot, "SURVIVES in our engine" if tot == 0 else "FAILS in our engine"))
