# Problem 6, Conjecture 6': the scalar bifurcation function of the level mode near q_0, with the archive's
# float solver for the stage game (gap_calib/nlmpbe.py, copied unchanged to code/run/nlmpbe_orig.py; we execute
# only its definitions, lines up to "# initial guess", and write our own outer loop on the FULL space, no oddness).
# For a level xi we iterate v <- T(v) - delta e_0, e_0 = (1, (1 - beta)/kappa), delta = Pi_new(0) - xi, until the
# rest of v settles; b(xi, q) := delta at the end. Zeros of b in xi are (approximate) equilibria with level xi.
# Usage: python -I p06_level_test.py PATH_TO_nlmpbe_orig.py a q xi1,xi2,... [maxit]
import sys, os, json, time
import numpy as np
src_path = sys.argv[1]; A = sys.argv[2]; QQ = sys.argv[3]; XIS = [float(x) for x in sys.argv[4].split(',')]
MAXIT = int(sys.argv[5]) if len(sys.argv) > 5 else 40
os.environ.setdefault('NLGRID', '21,201,201')
src = open(src_path).read()
head = src[:src.index('# initial guess')]
argv_save = sys.argv
sys.argv = ['nlmpbe.py', '1', '1', '0.5', '0.1', '1', A, QQ]
ns = {}
exec(compile(head, 'nlmpbe_head', 'exec'), ns)
sys.argv = argv_save
ps, es, we, stage = ns['ps'], ns['es'], ns['we'], ns['stage']
rho, kap, sig, a, q, beta, s, NP = ns['rho'], ns['kap'], ns['sig'], ns['a'], ns['q'], ns['beta'], ns['s'], ns['NP']
u_plus = ns['u_plus']

def Gfun(D):
    u = u_plus(D, a); psi = kap*(D/s - 1)/(beta*rho); R = (D - u)/(D - 1); X = (1 - u)*beta*rho*psi/(kap*(D - 1))
    return psi*(1 - q*rho) - ((1 - q*rho)*(q*kap*(1 + sig*rho*psi) + q*beta*rho*psi + (1 - q)*beta*rho*psi*R) + q*kap*rho*(q*(1 + sig*rho*psi) + (1 - q)*X))
Ds = np.linspace(s + 1e-6, 1 - 1e-6, 20000); g = np.array([Gfun(D) for D in Ds]); k = np.where(g[:-1]*g[1:] <= 0)[0]
D0 = Ds[k[0]]; psi0 = kap*(D0/s - 1)/(beta*rho); chi0 = psi0*(1 - beta*rho)/kap
M = 2.0; pibar = (kap*M/beta)*((1 - D0) - (D0 - s)*rho/(1 - rho))
x0 = (1 - beta)/kap
print('a=%s q=%s: linear D=%.5f psi=%.5f pi_bar=%.5f grid %s' % (A, QQ, D0, psi0, pibar, os.environ['NLGRID']), flush=True)

def T(Pi, Xf):
    Piu = np.zeros(NP); Xu = np.zeros(NP); kinds = []
    for i in range(NP):
        a1, a2, kd, ok, bk, *_ = stage(ps[i], Pi, Xf); Piu[i] = a1; Xu[i] = a2; kinds.append(kd)
    Pib = np.array([we@np.interp(rho*(p + es), ps, Pi) for p in ps]); Xb = np.array([we@np.interp(rho*(p + es), ps, Xf) for p in ps])
    Xc = Xb + sig*Pib + ps; Pic = beta*Pib + kap*Xc
    return (1 - q)*Piu + q*Pic, (1 - q)*Xu + q*Xc, kinds

c = NP//2
# Plain iteration v <- T(v) on the full space from the canonical linear profile plus the level xi e_0.
# Printed per step: level L_k = Pi_k(0) and the drift rate (L_{k+1} - L_k)/L_k. For |xi| <= pi_bar the profile stays
# affine and the rate is the linear one, mu(q) - 1; a different rate beyond pi_bar is the non-linear term N.
for xi in XIS:
    Pi = psi0*ps + xi; Xf = chi0*ps + xi*x0
    for it in range(MAXIT):
        t = time.time()
        Pin, Xn, kinds = T(Pi, Xf)
        nk = {kk: kinds.count(kk) for kk in set(kinds)}
        print(json.dumps(dict(a=float(A), q=float(QQ), xi0=xi, xi0_over_pibar=xi/pibar, step=it + 1, level=float(Pin[c]), rate=float((Pin[c] - Pi[c])/Pi[c]),
                              Xlevel_over_x0=float(Xn[c]/x0), nonaffine=float(np.abs(Pin - Pin[c] - np.polyfit(ps, Pin - Pin[c], 1)[0]*ps).max()),
                              kinds=nk, secs=time.time() - t)), flush=True)
        Pi, Xf = Pin, Xn
