# Problem 6(ii): the level mode on the Gaussian linear branch.
# L = level matrix (intercepts (pi0, x0) of affine outcome functions); derived in p06_level_mode.md.
# Claim tested: 1 is an eigenvalue of L  iff  (1-q)(1 - beta R) = q sigma kappa,
# and on the linear branch D(q) this happens at one q0; compare with the certified brackets for M_N.
# Run: python -I p06_level_mode.py > p06_level_mode.out
import numpy as np
from scipy.optimize import brentq

beta, kappa, sigma = 0.99, 0.1, 1.0

def u_plus(D, a):
    return (2 * D + a + np.sqrt(a * (a + 4 * D * (1 - D)))) / (2 * (1 + a))

def Rfun(D, a):
    if abs(1 - D) < 1e-13:
        return 1.0
    return (u_plus(D, a) - D) / (1 - D)

def psi_of(D, s, rho):
    return kappa * (D / s - 1) / (beta * rho)

def G0(D, s, rho, a):
    return psi_of(D, s, rho) * (1 - beta * rho * Rfun(D, a))

def G1(D, s, rho, a):
    K1 = (1 - rho) * (1 - beta * rho) - sigma * kappa * rho
    return psi_of(D, s, rho) * K1 - kappa

def q_of_D(D, s, rho, a):
    return G0(D, s, rho, a) / (G0(D, s, rho, a) - G1(D, s, rho, a))

def q_star(s, rho):
    return (1 - s) * (1 - beta * rho) / (rho * (s * beta + (1 - s) * (1 - beta * rho + sigma * kappa)))

def D_of_q(q, s, rho, a):
    f = lambda D: (1 - q) * G0(D, s, rho, a) + q * G1(D, s, rho, a)
    return brentq(f, s, 1.0, xtol=1e-15)

def Lmat(q, D, a):
    u = u_plus(D, a); R = Rfun(D, a)
    one_minus_R = (1 - u) / (1 - D) if abs(1 - D) > 1e-13 else 0.0
    return np.array([[(1 - q) * beta * R + q * (beta + kappa * sigma), q * kappa],
                     [-(1 - q) * (beta / kappa) * one_minus_R + q * sigma, q]])

def crit(q, s, rho, a):
    D = D_of_q(q, s, rho, a)
    R = Rfun(D, a)
    return (1 - q) * (1 - beta * R) - q * sigma * kappa     # = det(I - L)

def report(s, rho, a, label=""):
    DM = 1 - rho * (1 - s)
    qM = q_of_D(DM, s, rho, a)
    qs = q_star(s, rho)
    out = "s=%.4f rho=%.3f a=%g: qM=%.6f q*=%.6f" % (s, rho, a, qM, qs)
    lo_, hi_ = 1e-9, qs * (1 - 1e-12)
    c_lo, c_hi = crit(lo_, s, rho, a), crit(hi_, s, rho, a)
    if c_lo * c_hi > 0:
        out += "  | no crossing of det(I-L)=0 on (0, q*): det at 0+ = %.4f, at q* = %.4f" % (c_lo, c_hi)
        q0 = None
    else:
        q0 = brentq(lambda q: crit(q, s, rho, a), lo_, hi_, xtol=1e-14)
        D0 = D_of_q(q0, s, rho, a)
        ev = np.linalg.eigvals(Lmat(q0, D0, a))
        f0 = (q0 - qM) / (qs - qM)
        out += "  | q0=%.6f D0=%.6f f0=%.4f eig(L) at q0 = %s" % (q0, D0, f0, np.round(np.sort(ev.real), 6))
    print(out + ("  " + label if label else ""))
    return q0, qM, qs

print("== check of the thresholds against Table 1 of the paper (0.4294/0.6332; 0.1270/0.2212; 0.0922/0.2003) ==")
for s, rho in ((0.5, 0.5), (0.8, 0.5), (0.5, 0.8)):
    DM = 1 - rho * (1 - s)
    print("  s=%.1f rho=%.1f: qM=%.4f q*=%.4f" % (s, rho, q_of_D(DM, s, rho, 1.0), q_star(s, rho)))

print("\n== identity det(I-L) = (1-q)(1-beta R) - q sigma kappa (random test) ==")
rng = np.random.default_rng(1)
worst = 0
for _ in range(2000):
    q = rng.uniform(0, 1); D = rng.uniform(0.05, 0.999); a = 10 ** rng.uniform(-1, 1.5)
    L = Lmat(q, D, a)
    worst = max(worst, abs(np.linalg.det(np.eye(2) - L) - ((1 - q) * (1 - beta * Rfun(D, a)) - q * sigma * kappa)))
print("  max abs difference over 2000 draws: %.2e" % worst)

print("\n== crossing of the level eigenvalue on the Gaussian linear branch, computed model (s=1/2, a=1) ==")
print("   certified brackets for M_N: rho=0.5: f in (0.545,0.55); rho=0.55: (0.75,0.76); rho=0.6: (0.91,0.92);")
print("   at f=0.95 the crossing lies between rho=0.605 and 0.625; no pair for rho>=0.65, f<=0.99")
for rho in (0.5, 0.525, 0.55, 0.575, 0.59, 0.6, 0.605, 0.61, 0.62, 0.625, 0.63, 0.65, 0.7, 0.8, 0.9):
    report(0.5, rho, 1.0)

print("\n== level eigenvalue rho(L) at given points, computed model ==")
for rho in (0.5, 0.55, 0.6, 0.65, 0.7, 0.9):
    DM = 1 - rho * 0.5; qM = q_of_D(DM, 0.5, rho, 1.0); qs = q_star(0.5, rho)
    row = []
    for f in (0.1, 0.4, 0.545, 0.55, 0.7, 0.8, 0.95, 0.99):
        q = qM + f * (qs - qM); D = D_of_q(q, 0.5, rho, 1.0)
        row.append("f=%.3f: %.4f" % (f, max(abs(np.linalg.eigvals(Lmat(q, D, 1.0))))))
    print("  rho=%.2f  " % rho + "  ".join(row))

print("\n== where is f0 = 1 (edge of the region)? solve q0(rho) = q*(rho) at s=1/2, a=1 ==")
def edge(rho):
    qs = q_star(0.5, rho)
    return (1 - qs) * (1 - beta * 1.0) - qs * sigma * kappa   # det at D=1 (R=1)
print("  det(I-L) at q* (R=1): rho=0.5: %.4f, 0.6: %.4f, 0.7: %.4f, 0.9: %.4f" % tuple(edge(r) for r in (0.5, 0.6, 0.7, 0.9)))
print("  at D=1 the criterion reads q* = (1-beta)/(1-beta+sigma kappa) = %.6f" % ((1 - beta) / (1 - beta + sigma * kappa)))
def f0_minus(rho, target):
    q0, qM, qs = None, None, None
    DM = 1 - rho * 0.5; qM = q_of_D(DM, 0.5, rho, 1.0); qs = q_star(0.5, rho)
    q0 = brentq(lambda q: crit(q, 0.5, rho, 1.0), 1e-9, qs * (1 - 1e-12))
    return (q0 - qM) / (qs - qM) - target
for target in (0.95, 0.99):
    try:
        r = brentq(lambda rho: f0_minus(rho, target), 0.5, 0.9)
        print("  rho at which f0 = %.2f: %.4f" % (target, r))
    except Exception as e:
        print("  f0 = %.2f not reached in rho in [0.5, 0.9]: %s" % (target, e))

print("\n== the calibration's law: s=1/3, rho=0.8, q=0.265 (note reports level eigenvalue 1.0154 at a=18) ==")
for a in (1.0, 5.0, 18.0):
    s, rho, q = 1 / 3, 0.8, 0.265
    try:
        D = D_of_q(q, s, rho, a)
        ev = np.linalg.eigvals(Lmat(q, D, a))
        print("  a=%g: D(q)=%.5f, rho(L)=%.4f, det(I-L)=%.5f" % (a, D, max(abs(ev)), crit(q, s, rho, a)))
    except Exception as e:
        print("  a=%g: no zero of G(q,.) in (s,1): %s" % (a, e))
    report(s, rho, a)

print("\n== other a at s=1/2: does a crossing exist at rho=0.5? ==")
for a in (0.5, 1.0, 4.0, 10.0):
    report(0.5, 0.5, a)
    report(0.5, 0.7, a)
