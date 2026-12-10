"""Float prototype for the uniform-prior certificate: closed-form branch, IC conditions, and the D1 witness margins
in the two gaps (R = largest right end, z_R its type, max_z g_z(z_R))."""
import numpy as np, sys
s_, beta, kappa, sigma, rho, a = 0.5, 0.99, 0.1, 1.0, 0.5, 4.0
D = 17/24; psi = kappa*(D/s_-1)/(beta*rho); chi = psi*(1-beta*rho)/kappa; C = s_*rho*(chi+sigma*psi); B = D + C
sq = np.sqrt(a*(a+4*D*(1-D))); um = ((2*D+a)-sq)/(2*(1+a)); up = ((2*D+a)+sq)/(2*(1+a)); u0 = (D+a)/(1+a)
c = up + C; K = a*(1-up); kap = B*B + a*C*C
y = float(sys.argv[1]) if len(sys.argv) > 1 else 0.2; s = float(sys.argv[2]) if len(sys.argv) > 2 else 0.05
z1, z2 = y*(1-s), y*(1+s)
# pool: (Dy - wp)^2 + a(z1-wp)^2 = K z1^2, larger root
A1 = -2*(D*y + a*z1); A0 = (D*y)**2 + a*z1**2 - K*z1**2
wp = (-A1 + np.sqrt(A1*A1 - 4*(1+a)*A0))/(2*(1+a)); rp = wp + C*y
U2 = (D*y - wp)**2 + a*(z2-wp)**2
g = U2 - ((D-u0)*z2)**2 - a*((1-u0)*z2)**2
wb = u0*z2 + np.sqrt(g/(1+a)); vb = wb/z2
al = ((D+a)-(1+a)*um)/((1+a)*(um-up)); be = ((D+a)-(1+a)*up)/((1+a)*(up-um))
zofv = lambda v: z2*np.exp(al*np.log((v-um)/(vb-um)) + be*np.log((v-up)/(vb-up)))
f = lambda v: D*(D-v)/((D+a)-(1+a)*v)
print(f'u-={um:.6f} u0={u0:.6f} u+={up:.6f} c={c:.6f}  z1={z1} z2={z2} w_p={wp:.6f} w_p-u z1={wp-up*z1:.3e}  w_b={wb:.6f} w_b-w_p={wb-wp:.3e}  v_b={vb:.6f}')
print(f'branch: r\'(z2+) = f(v_b)+C = {f(vb)+C:.6f} vs B = {B:.6f}; backfire stretch: v>1 i.e. z in [z2, {zofv(1.0) if vb>1 else None}]')
# v_end: z(v)=1
lo, hi_ = up*(1+1e-300), vb
lo = up + 1e-30
for _ in range(200):
    mid = (lo+hi_)/2
    if zofv(mid) > 1: lo = mid
    else: hi_ = mid
vend = (lo+hi_)/2; print(f'v_end - u+ = {vend-up:.3e}; r(1) = {vend + C:.12f}')
# types
qs = np.exp(np.linspace(np.log(vend-up), np.log(vb-up), 4000)); vv = up + qs; zb = zofv(vv); wbv = vv*zb
zc = np.linspace(-1, z1, 6000); zp = np.linspace(z1, z2, 400)
Z = np.r_[zc, zp, zb]; W = np.r_[up*zc, np.full(zp.size, wp), wbv]; M = np.r_[zc, np.full(zp.size, y), zb]
U = (D*M - W)**2 + a*(Z - W)**2
def margins(r):
    mu = ((B + a*C)*r - a*C*Z)/kap; q = (U - a*(D*r - B*Z)**2/kap)/kap
    ok = q >= 0; e = np.where(ok, mu + np.sqrt(np.where(ok, q, 0)), -np.inf)
    i = np.argmax(e); R = e[i]; zr = Z[i]
    L = (B*zr - r)**2 + a*(Z + C*zr - r)**2
    return R, zr, (U - L).max(), ('conv' if i < zc.size else 'pool' if i < zc.size+zp.size else 'branch')
rb = wb + C*z2
for name, (r0, r1) in (('gap1', (c*z1, rp)), ('gap2', (rp, rb))):
    rs = np.r_[r0 + np.logspace(-12, -3, 10)*(r1-r0), np.linspace(r0, r1, 202)[1:-1], r1 - np.logspace(-12, -3, 10)*(r1-r0)]
    out = [margins(r) for r in rs]
    Rm = max(o[0] for o in out); worst = max(o[2] for o in out)
    pieces = set(o[3] for o in out)
    print(f'{name}: ({r0:.6f},{r1:.6f}) max R = {Rm:.4f}, worst max_z g_z(z_R) = {worst:.4e}, z_R pieces {pieces}, z_R range [{min(o[1] for o in out):.4f},{max(o[1] for o in out):.4f}]')
