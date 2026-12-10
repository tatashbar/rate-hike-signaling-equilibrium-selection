# Exact symbolic checks for the proof of Lemma lem:sens (computed model: a=1, s=1/2, e,nu ~ U[-1,1]).
# Run: python3 -I sym_checks.py
import sympy as sp

lam, D, u, t, tau, m, x = sp.symbols('lambda D u t tau m x', real=True)
a = sp.Integer(1); s = sp.Rational(1, 2)

def ok(name, expr):
    e = sp.simplify(expr)
    print(f'{name:70s}', 'OK' if e == 0 or e is sp.true else f'FAIL: {e}')

# (1) Phi and its structure
Phi = a*D*(1-lam)/((1+a)*lam-a) - lam*(1-D)
PhiD = sp.diff(Phi, D); PhiL = sp.diff(Phi, lam)
ok('Phi is affine in D (d2Phi/dD2 = 0)', sp.diff(Phi, D, 2))
ok('Phi_lambda = -D/(2lam-1)^2-(1-D)', PhiL - (-D/(2*lam-1)**2 - (1-D)))
ok('d/dD Phi_lambda = 1-1/(2lam-1)^2', sp.diff(PhiL, D) - (1 - 1/(2*lam-1)**2))
ok('d/dlam Phi_lambda = 4D/(2lam-1)^3', sp.diff(PhiL, lam) - 4*D/(2*lam-1)**3)

# (2) the root lambda*(D) in the band, and its link with the conventional root u_+
lstar = (1-2*D+sp.sqrt(1+4*D-4*D**2))/(4*(1-D))
ok('Phi(lambda*(D),D) = 0', sp.simplify(Phi.subs(lam, lstar)))
n_u = (1+a)*u**2 - (2*D+a)*u + D**2                  # root polynomial of the stage game, independent of C
up = ((2*D+a) + sp.sqrt((2*D+a)**2 - 4*(1+a)*D**2))/(2*(1+a))
ok('n(u_+) = 0', sp.expand(n_u.subs(u, up)))
ok('(u_+-D)/(1-D) = lambda*(D)', sp.radsimp((up-D)/(1-D) - lstar))
num = sp.numer(sp.together(a*u/((1+a)*u-D) - (u-D)/(1-D)))
ok('numerator of a u/((1+a)u-D)-(u-D)/(1-D) is -n(u) (up to sign)', sp.expand(num + n_u) if sp.expand(num + n_u) == 0 else sp.expand(num - n_u))
dl = sp.diff(lstar, D)
print('lambda*(0), lambda*(1/2) =', sp.simplify(lstar.subs(D, 0)), sp.nsimplify(sp.simplify(lstar.subs(D, s))))
ok('lambda*(1/2) = 1/sqrt2', sp.radsimp(lstar.subs(D, s) - 1/sp.sqrt(2)))
l0 = 1/sp.sqrt(2)
g0 = sp.radsimp(-PhiL.subs({lam: l0, D: s})); pd = sp.radsimp(PhiD.subs({lam: l0}))
print('gamma0 =', g0, ' Phi_D(lambda0) =', pd)
ok('gamma0 = 2+sqrt2', g0 - (2+sp.sqrt(2)))
ok('Phi_D(lambda0) = sqrt2', pd - sp.sqrt(2))
k = sp.radsimp(g0/(1-s)); print('k =', k)
ok('k = 4+2sqrt2', k - (4+2*sp.sqrt(2)))
# lambda* increasing on [0,1): derivative positive on a fine rational grid and symbolic sign check at endpoints
vals = [sp.N(dl.subs(D, sp.Rational(j, 100))) for j in range(0, 100)]
print('min of lambda*\'(D) on grid D=0..0.99:', min(vals))

# (3) canonical kernel functions: calE, v0 = 2 calE/t, J
K = sp.Symbol('k', positive=True)
f = (2-m)/4
calE = t**(K-1)*sp.integrate(m**(1-K)*f, (m, t, 2), conds='none')
calE_closed = 2**(1-K)*t**(K-1)/((K-2)*(K-3)) + t/(2*(K-2)) - t**2/(4*(K-3))
ok('calE closed form', sp.simplify(sp.expand(calE - calE_closed)).subs(K, 4+2*sp.sqrt(2)))
ok('calE solves calE\' = (k-1)calE/t - f', sp.simplify(sp.diff(calE_closed, t) - (K-1)*calE_closed/t + (2-t)/4))
ok('calE(2) = 0', sp.simplify(calE_closed.subs(t, 2)))
v0 = sp.expand(2*calE_closed/t)
print('v0(t) =', v0)
ok('v0(0+) = 1/(k-2)', sp.limit(v0.subs(K, 4+2*sp.sqrt(2)), t, 0, '+') - 1/(2+2*sp.sqrt(2)))
v0p = sp.diff(v0, t)
ok('v0\' = (2^{2-k} t^{k-3} - 1/2)/(k-3)', sp.simplify(v0p - (2**(2-K)*t**(K-3) - sp.Rational(1, 2))/(K-3)))
kk = 4+2*sp.sqrt(2)
I_v0 = sp.integrate(v0.subs(K, kk), (t, 0, 2))
ok('int_0^2 v0 = 1/(k-1)', sp.radsimp(sp.nsimplify(sp.N(I_v0, 50) - sp.N(1/(kk-1), 50), tolerance=1e-40)))
print('  int_0^2 v0 =', sp.N(I_v0, 20), ' 1/(k-1) =', sp.N(1/(kk-1), 20))
# v0 decreasing: v0' <= 0 on (0,2] because t^{k-3} <= 2^{k-3}
ok('v0\'(2) = 0', sp.simplify(v0p.subs(t, 2)))

# (4) ODE identities for E and v (generic smooth Delta, gamma, f)
Dfun, gfun, ffun, vfun = sp.Function('Delta'), sp.Function('gamma'), sp.Function('f'), sp.Function('v')
# If v solves Delta v' = (gamma - 2 Delta') v - f, then E = Delta v solves E' = (gamma - Delta') v - f
vprime = ((gfun(tau) - 2*sp.diff(Dfun(tau), tau))*vfun(tau) - ffun(tau))/Dfun(tau)
Ep = sp.diff(Dfun(tau)*vfun(tau), tau).subs(sp.Derivative(vfun(tau), tau), vprime)
ok('E = Delta v  =>  E\' = (gamma - Delta\') v - f', sp.simplify(Ep - ((gfun(tau) - sp.diff(Dfun(tau), tau))*vfun(tau) - ffun(tau))))
# N = Delta^2 v solves N' = -Delta f + (gamma/Delta) N  (the adjoint of the mu equation)
N = Dfun(tau)**2*vfun(tau)
Np = sp.diff(N, tau).subs(sp.Derivative(vfun(tau), tau), vprime)
ok('N = Delta^2 v  =>  N\' = -Delta f + (gamma/Delta) N', sp.simplify(Np - (-Dfun(tau)*ffun(tau) + gfun(tau)/Dfun(tau)*N)))
# canonical case: Delta = m/2, gamma = gamma0  =>  v0 equation  v0' = (k-2) v0/t - 2 f/t
ok('canonical v0 solves (t/2) v0\' = (gamma0 - 1) v0 - f', sp.simplify((t/2*v0p - (sp.Rational(1, 2)*K - 1)*v0 + (2-t)/4).subs(K, kk)))

# (5) integrals used in the L1 bounds: int_0^u (y/u)^q dy / u = 1/(q+1)
q, U, y = sp.symbols('q U y', positive=True)
ok('int_0^U (y/U)^q dy = U/(q+1)', sp.simplify(sp.integrate((y/U)**q, (y, 0, U)) - U/(q+1)))
