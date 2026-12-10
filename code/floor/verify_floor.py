# Independent verification of the hard-floor stage results (written for the draft, not reusing helper code).
import numpy as np, sympy as sp
from scipy.optimize import brentq

# 1. Symbolic identity P0^2 - P1^2 = a (r0 - c z0)((2-c) z0 - r0) on (E), using (B-c)^2 = a c (1-c), K = a(1-c)
B, a, c, z0, r0, mu = sp.symbols('B a c z0 r0 mu', real=True)
K = a*(1-c)
P0 = B*mu - r0; P1 = (B-c)*z0
# (E): (B mu - r0)^2 = K z0^2 - a (z0 - r0)^2  -> substitute P0^2
P0sq = K*z0**2 - a*(z0-r0)**2
lhs = P0sq - P1**2
lhs = lhs.subs((B-c)**2, a*c*(1-c))  # not used directly; expand instead
lhs = sp.expand(K*z0**2 - a*(z0-r0)**2 - a*c*(1-c)*z0**2)
rhs = sp.expand(a*(r0-c*z0)*((2-c)*z0-r0))
print("identity residual:", sp.simplify(lhs-rhs))
# also check K: L(cz,z,z) = (B-c)^2 z^2 + a(1-c)^2 z^2 = a c(1-c) z^2 + a (1-c)^2 z^2 = a(1-c) z^2
print("K check:", sp.simplify(a*c*(1-c)+a*(1-c)**2 - a*(1-c)))

def up(D, a):
    return ((2*D+a)+np.sqrt(a*(a+4*D*(1-D))))/(2*(1+a))

# 2. Random test of the corrected sign rule (P0 computed from (E), mu solved, not assumed)
rng = np.random.default_rng(1)
mism = 0; n = 0
for _ in range(200000):
    Bv = rng.uniform(0.02, 0.98); av = rng.uniform(0.02, 20); cv = up(Bv, av); Kv = av*(1-cv)
    zv = -rng.uniform(0.01, 1); rv = cv*zv - rng.uniform(0, 1.5)
    rest = Kv*zv**2 - av*(zv-rv)**2
    if rest < 0: continue
    for sgn in (1, -1):
        P0v = sgn*np.sqrt(rest); muv = (P0v + rv)/Bv
        if not (muv < zv): continue
        P1v = (Bv-cv)*zv; J = P1v - P0v
        if abs(J) < 1e-12: continue
        n += 1
        rule_neg = (P0v > 0) and (rv > (2-cv)*zv)
        if rule_neg != (J < 0): mism += 1
print(f"sign rule: {n} cases, {mism} mismatches with 'J<0 iff P0>0 and r0>(2-c)z0'")

# 3. Uniform types on [-1,1]: family A (floor pool) and family B (pool above floor)
lo, hi = -1.0, 1.0
def L(Bv, av, r, m, z): return (Bv*m-r)**2 + av*(z-r)**2
def famA(Bv, av, rl):
    cv = up(Bv, av); Kv = av*(1-cv)
    Psi = lambda z: L(Bv, av, rl, (lo+z)/2, z) - Kv*z*z
    zs = np.linspace(max(rl/cv, lo+1e-9), -1e-9, 4001); v = Psi(zs)
    out = []
    for i in np.where(np.diff(np.sign(v)) != 0)[0]:
        z = brentq(Psi, zs[i], zs[i+1]); P0v = Bv*(lo+z)/2 - rl; out.append((z, (Bv-cv)*z - P0v))
    return out
def famB(Bv, av, rl, nz=3000):
    cv = up(Bv, av); Kv = av*(1-cv); FIlo = (Bv+av)*lo/(1+av)
    if FIlo > rl: return []
    out = []
    for z in np.linspace(lo+1e-4, -1e-4, nz):
        m = (lo+z)/2
        # (E) quadratic in r: (Bm-r)^2 + a(z-r)^2 = K z^2
        A2 = 1+av; A1 = -2*(Bv*m+av*z); A0 = (Bv*m)**2 + av*z*z - Kv*z*z; d = A1*A1-4*A2*A0
        if d < 0: continue
        for r in ((-A1-np.sqrt(d))/(2*A2), (-A1+np.sqrt(d))/(2*A2)):
            if rl < r <= cv*z and L(Bv, av, rl, lo, lo) >= L(Bv, av, r, m, lo):
                out.append((z, r, (Bv-cv)*z - (Bv*m - r)))
    return out

print("\nFamily A, B=0.5, a=1 (note: J=+0.015 at -0.465, +0.066 at -0.327, +0.110 at -0.258; J<0 for r_l<=-0.53)")
for rl in (-0.70, -0.60, -0.53, -0.50, -0.465, -0.40, -0.327, -0.258, -0.23, -0.21):
    A = famA(0.5, 1.0, rl)
    print(f"  r_l={rl:+.3f}: " + (", ".join(f"z0={z:+.4f} J={J:+.4f}" for z, J in A) or "none"))
for Bv, av, rl in ((0.8, 1, -0.525), (0.5, 4, -0.282)):
    print(f"Family A B={Bv} a={av} r_l={rl}:", [(round(z, 4), round(J, 4)) for z, J in famA(Bv, av, rl)])

# 4. Selection-free sign, spot check: on a grid, does J_A >= 0 imply J_B >= 0 for every family-B member at that floor?
viol = 0; pairs = 0; maxJB = -1
for Bv in np.linspace(0.1, 0.9, 9):
    for av in (0.1, 0.3, 1, 3, 10):
        cv = up(Bv, av)
        for rl in np.linspace(-0.98*cv, -0.02, 25):
            A = famA(Bv, av, rl)
            if not A: continue
            Bf = famB(Bv, av, rl, nz=600)
            JA = [J for _, J in A]
            for _, _, JB in Bf:
                pairs += 1; maxJB = max(maxJB, JB)
                if min(JA) >= 0 and JB < -1e-10: viol += 1
print(f"\nselection-free sign spot check: {pairs} family-B members, {viol} with J_B<0 while J_A>=0; max J_B={maxJB:.3f}")

# 5. Brute-force PBE + D1 deviation check for a few equilibria (uniform types)
def check(Bv, av, rl, z0, r0):
    cv = up(Bv, av); Kv = av*(1-cv); m0 = (lo+z0)/2
    types = np.linspace(lo, hi, 4001)
    U = np.where(types <= z0, L(Bv, av, r0, m0, types), Kv*types**2)
    worst = -np.inf
    for r in np.linspace(rl, cv*hi+1.5, 8001):
        if abs(r-r0) < 1e-12: m = m0
        elif cv*z0 <= r <= cv*hi: m = r/cv
        else:
            Ut = U - av*types**2  # tilde U
            H = Ut + 2*av*types*r
            m = types[np.argmax(H)]  # D1 survivor (nested gain sets)
        g = U - L(Bv, av, r, m, types)
        worst = max(worst, g.max())
    return worst
print("\nbrute-force best deviation gain (should be <= ~0):")
for Bv, av, rl in ((0.5, 1, -0.327), (0.5, 1, -0.6), (0.8, 1, -0.525), (0.5, 4, -0.282)):
    for z, J in famA(Bv, av, rl):
        print(f"  A B={Bv} a={av} r_l={rl} z0={z:+.4f} J={J:+.4f}: max gain {check(Bv, av, rl, z, rl):+.2e}")
Bf = famB(0.5, 1, -0.322, nz=1500)
for k in (0, len(Bf)//2, len(Bf)-1):
    z, r, J = Bf[k]
    print(f"  B-family B=0.5 a=1 r_l=-0.322 z0={z:+.4f} r0={r:+.4f} J={J:+.4f}: max gain {check(0.5, 1, -0.322, z, r):+.2e}")
