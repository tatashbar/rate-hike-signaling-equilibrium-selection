"""Numerical verification of the two examples in STDD1.tex (C = 0).

X2: types in [-z_b, z_b] play the backfiring rate c_- z; at +-z_b the rate jumps to
    +-r_b with r_b = 2 FI z_b - c_- z_b; above z_b (below -z_b) the local-IC branch
    (correct beliefs) runs to the end type; type z_b mixes over [r_a, r_b] (mirror at -z_b),
    and after a gap rate r the belief is m(r) = (r - sqrt(J(r)))/B (mirror below 0).
X1: types with |z| >= delta play c_+ z; types with |z| < delta play
    c_+ delta sgn(z) sqrt(|z|/delta), with beliefs that give the envelope payoff.

For each, we check on fine grids: every type's loss from its own option equals the
envelope value, no type gains from any on-path option (incl. gap options), every
belief lies in I, and no type gains at rates beyond the range with the D1 belief
(the end type).  Run: cd /tmp && python3 -I <this file>
"""
import numpy as np
from scipy.integrate import solve_ivp

def roots(B, a):
    disc = np.sqrt((2*B + a)**2 - 4*(1 + a)*B**2)
    return ((2*B + a) - disc)/(2*(1 + a)), ((2*B + a) + disc)/(2*(1 + a))

def L(r, m, z, B, a):
    return (B*m - r)**2 + a*(z - r)**2

def branch(z0, r0, z1, B, a):
    """local-IC ODE r'(z) = B(Bz-r)/((B+a)z-(1+a)r), correct beliefs, from (z0,r0) to z1."""
    f = lambda z, r: [B*(B*z - r[0])/((B + a)*z - (1 + a)*r[0])]
    sol = solve_ivp(f, (z0, z1), [r0], rtol=1e-12, atol=1e-14, dense_output=True)
    assert sol.success
    return sol.sol

def check_profile(name, B, a, lo, hi, opts_own, opts_all, end_rates):
    """opts_own: list of (z, r, m) for a grid of types (their own option);
    opts_all: array of all on-path options (r, m); end_rates: (r_lo, r_hi)."""
    Z = np.array([o[0] for o in opts_own]); Rown = np.array([o[1] for o in opts_own]); Mown = np.array([o[2] for o in opts_own])
    Uown = L(Rown, Mown, Z, B, a)
    R = opts_all[:, 0]; Mb = opts_all[:, 1]
    assert np.all(Mb >= lo - 1e-12) and np.all(Mb <= hi + 1e-12), "belief outside I"
    worst = np.inf
    for i in range(0, len(Z)):
        best_dev = np.min(L(R, Mb, Z[i], B, a))
        worst = min(worst, best_dev - Uown[i])
    # beyond the range: D1 belief is the end type (unique maximiser of H)
    Uhi = Uown[np.argmax(Z)]; Ulo = Uown[np.argmin(Z)]
    rr_hi = end_rates[1] + np.linspace(1e-9, 3.0, 4000)
    rr_lo = end_rates[0] - np.linspace(1e-9, 3.0, 4000)
    g_hi = max(np.max(Uown[i] - L(rr_hi, hi, Z[i], B, a)) for i in range(0, len(Z), 7))
    g_lo = max(np.max(Uown[i] - L(rr_lo, lo, Z[i], B, a)) for i in range(0, len(Z), 7))
    print(f"{name}: B={B}, a={a}, I=[{lo},{hi}]")
    print(f"   min over types of (best on-path deviation - own loss) = {worst:.3e}  (should be >= -1e-10)")
    print(f"   max gain beyond the top with belief hi = {g_hi:.3e}, below the bottom with belief lo = {g_lo:.3e}  (should be <= 1e-10)")
    print(f"   belief range on path: [{Mb.min():.4f}, {Mb.max():.4f}]")
    return worst >= -1e-10 and g_hi <= 1e-10 and g_lo <= 1e-10

def example_X2(B, a, lo, hi, zb, n=3001, ngap=3001):
    cm, cp = roots(B, a)
    FI = (B + a)/(1 + a)
    assert zb*(np.sqrt(a*(1 - cm)) - cm) <= B*min(hi, -lo) and zb < min(hi, -lo)
    ra, rb = cm*zb, 2*FI*zb - cm*zb
    up = branch(zb, rb, hi, B, a)
    dn = branch(-zb, -rb, lo, B, a)
    own = []
    for zz in np.linspace(lo, hi, n):
        if abs(zz) <= zb:
            own.append((zz, cm*zz, zz))
        elif zz > zb:
            own.append((zz, up(zz)[0], zz))
        else:
            own.append((zz, dn(zz)[0], zz))
    # check the branches are increasing and stay above FI on the top side
    zz_up = np.linspace(zb, hi, 2001); rup = up(zz_up)[0]
    assert np.all(np.diff(rup) > 0) and np.all(rup > FI*zz_up - 1e-12)
    zz_dn = np.linspace(lo, -zb, 2001); rdn = dn(zz_dn)[0]
    assert np.all(np.diff(rdn) > 0)
    U = a*(1 - cm)*zb**2
    gap = np.linspace(ra, rb, ngap)
    J = U - a*(zb - gap)**2
    assert np.all(J >= (B*zb - gap)**2 - 1e-13)
    mg = (gap - np.sqrt(J))/B
    # z_b is indifferent across the gap
    assert np.max(np.abs(L(gap, mg, zb, B, a) - U)) < 1e-12
    gap_opts = np.column_stack([gap, mg])
    gap_opts_neg = np.column_stack([-gap, -mg])
    allopts = np.vstack([np.array([[o[1], o[2]] for o in own]), gap_opts, gap_opts_neg])
    ok = check_profile("X2 (gap filled by a mixing type)", B, a, lo, hi, own, allopts, (dn(lo)[0], up(hi)[0]))
    inflation_inside = (B - cm)  # per unit type, positive: the shock backfires on (-z_b, z_b)
    print(f"   c_- = {cm:.6f}, c_+ = {cp:.6f}, r_a = {ra:.6f}, r_b = {rb:.6f}, r(hi) = {up(hi)[0]:.6f} vs FI(hi) = {FI*hi:.6f}")
    print(f"   inside (-z_b,z_b) inflation = (B-c_-) z = {inflation_inside:.4f} z: a hike backfires")
    return ok

def example_X1(B, a, lo, hi, dl, n=4001):
    cm, cp = roots(B, a)
    c = cp
    assert dl*(c + np.sqrt(a*c)) <= B*min(hi, -lo) and dl < min(hi, -lo)
    Ut0 = a*c*dl**2/3
    own = []
    for zz in np.linspace(lo, hi, n):
        if abs(zz) >= dl:
            own.append((zz, c*zz, zz))
        else:
            s = abs(zz)
            r = np.sign(zz)*c*dl*np.sqrt(s/dl)
            Ut = Ut0 - 2*a*c*dl*(2.0/3.0)*s**1.5/np.sqrt(dl)
            J = Ut + 2*a*zz*r - a*r**2
            assert J > 0
            m = (r - np.sign(zz)*np.sqrt(J))/B if zz != 0 else np.sqrt(J)/B
            assert abs(L(r, m, zz, B, a) - (Ut + a*zz**2)) < 1e-12
            own.append((zz, r, m))
    allopts = np.array([[o[1], o[2]] for o in own])
    ok = check_profile("X1 (beliefs unrestricted after single-type rates)", B, a, lo, hi, own, allopts, (c*lo, c*hi))
    return ok

if __name__ == "__main__":
    res = []
    res.append(example_X2(0.5, 1.0, -1.0, 1.0, 0.3))
    res.append(example_X2(0.9, 0.3, -0.7, 1.3, 0.2))
    res.append(example_X2(0.2, 4.0, -1.0, 2.0, 0.08))
    res.append(example_X1(0.5, 1.0, -1.0, 1.0, 0.1))
    res.append(example_X1(0.9, 0.3, -0.7, 1.3, 0.1))
    print("ALL NUMERICAL CHECKS PASSED" if all(res) else "SOME CHECK FAILED")
