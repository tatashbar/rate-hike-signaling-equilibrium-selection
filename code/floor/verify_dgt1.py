# Independent spot checks of thm12-extend/neofisher/D_gt_1_note.md (own code; no helper code reused).
import numpy as np, sympy as sp
from scipy.integrate import quad, solve_ivp

# --- symbolic identities -------------------------------------------------------
u, D, a, z, C = sp.symbols('u D a z C', real=True)
E = (D+a) - (1+a)*u
N = (1+a)*u**2 - (2*D+a)*u + D**2
K = (1+a)*u**2 - 2*(D+a)*u + D**2
V = (D-u)**2 + a*(1-u)**2
uF = (D+a)/(1+a)
print("N = (D-u)^2 - a u(1-u):", sp.simplify(N - ((D-u)**2 - a*u*(1-u))))
print("K = V - a:", sp.simplify(K - (V - a)), "  K - N = -a u:", sp.simplify(K - N + a*u))
print("N(uF) - aD(D-1)/(1+a):", sp.simplify(N.subs(u, uF) - a*D*(D-1)/(1+a)))
print("K(uF) - a(D(D-2)-a)/(1+a):", sp.simplify(K.subs(u, uF) - a*(D*(D-2)-a)/(1+a)))
print("K(1) - ((D-1)^2-a):", sp.simplify(K.subs(u, 1) - ((D-1)**2 - a)))
w = D/(2*D-1)
print("N(D/(2D-1))(2D-1)^2/D - (D-1)(4D(D-1)-a):", sp.simplify(sp.expand(N.subs(u, w)*(2*D-1)**2/D - (D-1)*(4*D*(D-1)-a))))
# Lemma 1: local IC r'(P + aQ) = B P + a C Q with P=(D-u)z, Q=(1-u)z, B = C + D
Bs = C + D
P = (D-u)*z; Q = (1-u)*z
rp = (Bs*P + a*C*Q)/(P + a*Q)
print("r'-C - D(D-u)/E:", sp.simplify(rp - C - D*(D-u)/E))
print("r'-B + aD(1-u)/E:", sp.simplify(rp - Bs + a*D*(1-u)/E))
print("z u' = r' - (C+u) = N/E:", sp.simplify(rp - (C+u) - N/E))
# Deterrence in the full pool (Theorem 7): min_r of (BM-r)^2 + a((1+C)M-r)^2 - aM^2
M, r = sp.symbols('M r', positive=True)
f = (Bs*M - r)**2 + a*((1+C)*M - r)**2 - a*M**2
rs = sp.solve(sp.diff(f, r), r)[0]
print("full-pool min at z=M minus aM^2[(D-1)^2/(1+a)-1]:", sp.simplify(f.subs(r, rs) - a*M**2*((D-1)**2/(1+a) - 1)))

# --- numerical helpers -----------------------------------------------------------
def roots_N(Dv, av):
    disc = (2*Dv+av)**2 - 4*(1+av)*Dv**2
    if disc < 0: return None
    return ((2*Dv+av) - np.sqrt(disc))/(2*(1+av)), ((2*Dv+av) + np.sqrt(disc))/(2*(1+av))
def Phi_closed(uv, Dv, av):
    um, up = roots_N(Dv, av); uF = (Dv+av)/(1+av)
    al = (Dv+av-(1+av)*up)/((1+av)*(up-um))
    return ((uv-up)/(uF-up))**al * ((uv-um)/(uF-um))**(-1-al)
def Phi_int(uv, Dv, av):
    uF = (Dv+av)/(1+av)
    g = lambda t: (Dv+av-(1+av)*t)/((1+av)*t*t-(2*Dv+av)*t+Dv*Dv)
    return np.exp(-quad(g, uv, uF, limit=200, epsabs=1e-13, epsrel=1e-13)[0])

print("\nTheorem 5: closed form vs quadrature of d ln z/du = E/N")
for Dv, av in ((1.1579, 1.0), (1.089, 10.0), (1.3, 2.0), (1.05, 0.5)):
    um, up = roots_N(Dv, av)
    errs = [abs(Phi_closed(x, Dv, av) - Phi_int(x, Dv, av)) for x in np.linspace(up+1e-3, (Dv+av)/(1+av), 7)]
    print(f"  D={Dv} a={av}: u-={um:.4f} u+={up:.4f} D/(2D-1)={Dv/(2*Dv-1):.4f}  max|closed-int|={max(errs):.1e}  Phi(1)={Phi_closed(1.0, Dv, av):.4f}")
vals = []
for Dv in np.linspace(1.01, 1.6, 60):
    for av in np.geomspace(4*Dv*(Dv-1)*1.0001, 100, 60):
        vals.append(Phi_closed(1.0, Dv, av))
print(f"  Phi(1) over D in [1.01,1.6], a in [4D(D-1),100]: min {min(vals):.3f} max {max(vals):.3f}")

# --- brute-force PBE/D1 check of the Theorem 5 profile, uniform types on [-1,1] ----
def profile_T5(Dv, av, Cv, n=4001):
    um, up = roots_N(Dv, av); uF = (Dv+av)/(1+av)
    us = up + (uF-up)*np.linspace(0, 1, 20001)[1:]**3
    zs = Phi_closed(us, Dv, av)  # z/hi on the positive side, increasing in u
    types = np.linspace(-1, 1, n)
    uu = np.interp(np.abs(types), zs, us, left=up)
    rr = (Cv + uu)*types
    return types, rr
def Lf(Bv, Cv, av, r, m, zz): return (Bv*m - r)**2 + av*(zz + Cv*m - r)**2
def check_profile(types, rr, Bv, Cv, av, beliefs_onpath, offpath_belief):
    U = Lf(Bv, Cv, av, rr, beliefs_onpath, types)
    worst_on = 0.0
    for j in range(0, len(types), 4):
        g = U - Lf(Bv, Cv, av, rr[j], beliefs_onpath[j], types)
        worst_on = max(worst_on, g.max())
    worst_off = 0.0
    for rv in offpath_belief['rates']:
        m = offpath_belief['belief'](rv)
        worst_off = max(worst_off, (U - Lf(Bv, Cv, av, rv, m, types)).max())
    return worst_on, worst_off, U

print("\nTheorem 5 profile, brute force (max gain from mimicry / from off-path rates; should be <= ~0):")
for Dv, av, Cv in ((1.1579, 1.0, 0.0), (1.1579, 1.0, 0.205), (1.089, 10.0, 0.3)):
    Bv = Dv + Cv
    types, rr = profile_T5(Dv, av, Cv)
    mono = np.all(np.diff(rr) > 0)
    rates = np.concatenate([np.linspace(rr[-1]+1e-6, rr[-1]+3, 300), np.linspace(rr[0]-3, rr[0]-1e-6, 300)])
    off = dict(rates=rates, belief=lambda rv, rr=rr: 1.0 if rv > rr[-1] else -1.0)
    won, woff, U = check_profile(types, rr, Bv, Cv, av, types, off)
    # local slope at 0 and backfire band
    i0 = len(types)//2
    slope0 = (rr[i0+1]-rr[i0-1])/(types[i0+1]-types[i0-1])
    d = np.gradient(rr, types); back = types[(d < Bv) & (types > 0)]
    print(f"  D={Dv} a={av} C={Cv}: increasing={mono} on-path gain {won:.1e} off-path gain {woff:.1e} r'(0)~{slope0:.4f} vs c+={Cv+roots_N(Dv,av)[1]:.4f}  backfire for 0<z<{back.max():.3f} (Phi(1)={Phi_closed(1.0,Dv,av):.3f})")
    if Cv == 0.0:
        # D1 survivor at off-path rates for C=0 is the maximiser of H(z) = Ut + 2 a z r (nested gain sets)
        Ut = U - av*types**2
        ok = all(types[np.argmax(Ut + 2*av*types*rv)] == (1.0 if rv > 0 else -1.0) for rv in rates)
        print(f"    C=0 D1 survivor is the end type at every tested off-path rate: {ok}")

# --- Theorem 6: inaction band with Riley tails -----------------------------------
def z1_formula(Dv, av):
    uF = (Dv+av)/(1+av)
    disc = (Dv+av)**2 - (1+av)*Dv**2
    u1 = ((Dv+av) - np.sqrt(disc))/(1+av)
    h = (2*Dv+av)/(2*(1+av)); k = np.sqrt(av*(4*Dv*(Dv-1)-av))/(2*(1+av))
    val = np.sqrt(Dv*(Dv-1)/((1+av)*u1)) * np.exp(-(av/(2*(1+av)*k))*(np.arctan((uF-h)/k) - np.arctan((u1-h)/k)))
    return u1, val
def z_of_u_int(uv, Dv, av): return Phi_int(uv, Dv, av)
print("\nTheorem 6: z1/M formula vs quadrature")
for Dv, av in ((1.4, 0.5), (1.8, 0.5), (1.4, 1.5), (2.2, 1.0)):
    if not (Dv*(Dv-2) < av < 4*Dv*(Dv-1)): continue
    u1, zf = z1_formula(Dv, av)
    print(f"  D={Dv} a={av}: u1={u1:.4f} z1/M formula={zf:.10f} quad={z_of_u_int(u1, Dv, av):.10f}  (D-1)^2={(Dv-1)**2:.3f} -> tails backfire near band: {u1<1}")

def profile_T6(Dv, av, Cv, n=4001):
    uF = (Dv+av)/(1+av); u1, z1 = z1_formula(Dv, av)
    us = np.linspace(u1, uF, 3001); zs = np.array([Phi_closed_free(x, Dv, av) for x in us])
    types = np.linspace(-1, 1, n)
    inpool = np.abs(types) <= z1
    uu = np.interp(np.abs(types), zs, us)
    rr = np.where(inpool, 0.0, (Cv+uu)*types)
    bel = np.where(inpool, 0.0, types)
    return types, rr, bel, z1, u1
def Phi_closed_free(uv, Dv, av):  # works with no real roots of N: integrate numerically
    return Phi_int(uv, Dv, av)

print("\nTheorem 6 profile, brute force (C=0 gap belief z1; C>0 gap belief z1 as in the note):")
for Dv, av, Cv in ((1.4, 0.5, 0.0), (1.8, 0.5, 0.0), (1.4, 0.5, 0.2)):
    Bv = Dv + Cv
    types, rr, bel, z1, u1 = profile_T6(Dv, av, Cv)
    r1 = (Cv+u1)*z1
    rates = np.concatenate([np.linspace(1e-6, r1-1e-6, 200), np.linspace(-r1+1e-6, -1e-6, 200),
                            np.linspace(rr[-1]+1e-6, rr[-1]+3, 200), np.linspace(rr[0]-3, rr[0]-1e-6, 200)])
    def beliefo(rv, rr=rr, z1=z1, r1=r1):
        if 0 < rv < r1: return z1
        if -r1 < rv < 0: return -z1
        return 1.0 if rv > 0 else -1.0
    won, woff, U = check_profile(types, rr, Bv, Cv, av, bel, dict(rates=rates, belief=beliefo))
    msg = ""
    if Cv == 0.0:
        Ut = U - av*types**2
        surv = [types[np.argmax(Ut + 2*av*types*rv)] for rv in rates[:400]]
        msg = f" C=0 gap D1 survivor = +-z1: {np.allclose(np.abs(surv), z1, atol=2e-3)}"
    i = np.searchsorted(types, z1+1e-9)
    print(f"  D={Dv} a={av} C={Cv}: z1={z1:.4f} on-path gain {won:.1e} off-path gain {woff:.1e}.{msg}")
    print(f"    inflation just above z1: {(Bv*bel[i]-rr[i]):+.4f} (in band: 0) -> discrete exit from band raises inflation by (D-u1)z1 = {(Dv-u1)*z1:+.4f}")

# --- Theorem 7: complete pool --------------------------------------------------------
print("\nTheorem 7: complete pool at r=0, belief +-M off path")
for Dv, av, Cv in ((2.5, 1.0, 0.0), (2.5, 1.25, 0.3), (2.5, 1.3, 0.0)):
    Bv = Dv + Cv; types = np.linspace(-1, 1, 2001); U = av*types**2
    rates = np.linspace(-4, 4, 4001)
    worstM = max((U - Lf(Bv, Cv, av, rv, 1.0, types)).max() for rv in rates if rv != 0)
    print(f"  D={Dv} a={av} C={Cv} (D(D-2)={Dv*(Dv-2):.3f}): best gain under belief M for all r: {worstM:+.2e}")
