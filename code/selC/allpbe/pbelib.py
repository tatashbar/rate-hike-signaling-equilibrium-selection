# CHECKS_36: small brute-force PBE checker for profiles of G(B,C,a) made of linear rays and point offers.
# A profile: list of pieces. A ray piece ('ray', zlo, zhi, k) means types in [zlo,zhi] play r = k z with belief z.
# An offer piece ('offer', r, m) is an on-path rate with posterior mean m.  The assignment of types is not needed
# for IC: we check that every type's equilibrium loss U(z), given as a function, equals the min over all on-path
# offers (so the assigned choice is optimal), and that off-path rates are deterred by the stated belief rule.
import numpy as np

class Game:
    def __init__(s, B, C, a):
        s.B, s.C, s.a = B, C, a; s.D = B - C
    def L(s, r, m, z):
        return (s.B*m - r)**2 + s.a*(z + s.C*m - r)**2

def min_over_offers(g, pieces, z):
    """min over on-path offers of the loss of type z (vector)."""
    best = np.full_like(z, np.inf)
    for p in pieces:
        if p[0] == 'offer':
            best = np.minimum(best, g.L(p[1], p[2], z))
        else:
            _, zlo, zhi, k = p
            zz = np.linspace(zlo, zhi, 4001)
            # loss of type z at the ray point zz: (B zz - k zz)^2 + a(z + C zz - k zz)^2 ; minimize over zz exactly
            # it is a convex quadratic in zz: A zz^2 - 2 b(z) zz + const
            A = (g.B - k)**2 + g.a*(g.C - k)**2
            bz = -g.a*z*(g.C - k)
            zst = np.clip(bz/A, zlo, zhi)
            best = np.minimum(best, (g.B*zst - k*zst)**2 + g.a*(z + g.C*zst - k*zst)**2)
    return best

def check_ic(g, pieces, U, zgrid):
    """max over types of U(z) - min_offers L : must be <= tiny (U is the loss of the assigned choice)."""
    return float(np.max(U(zgrid) - min_over_offers(g, pieces, zgrid)))

def check_offpath(g, U, zgrid, rates, belief):
    """min over (rates, types) of L(r, belief(r), z) - U(z); >= 0 means deterred. belief may return an array of
    candidate beliefs; then the best (most deterring) candidate is used for that rate."""
    Uz = U(zgrid); worst = np.inf; arg = None
    for r in rates:
        ms = np.atleast_1d(belief(r))
        vals = [np.min(g.L(r, m, zgrid) - Uz) for m in ms]
        v = max(vals)
        if v < worst: worst, arg = v, r
    return float(worst), arg
