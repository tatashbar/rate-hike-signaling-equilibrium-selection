# High-precision check of the kappa closed form (real and complex cases), 40 digits, adaptive quad split at many points.
import mpmath as mp, random
mp.mp.dps = 40
def kint(B, C, a):
    D = B - C; cf = (B + a*(1 + C))/(1 + a); s = 1 + C
    q = lambda x: (1 + a)*x**2 - (2*B + 2*a*C + a)*x + B**2 + a*C*(1 + C)
    return mp.e**(-mp.quad(lambda x: (1 + a)*(cf - x)/q(x), mp.linspace(s, cf, 40)))
def kcf(B, C, a):
    D = B - C; pre = mp.sqrt(a*D/((1 + a)*(D - 1))); d = 4*D*(D - 1) - a
    if d > 0:
        mu = mp.sqrt(a*d); E = (a/mu)*(mp.atan(a/mu) + mp.atan((2*(D - 1) - a)/mu))
    else:
        nu = mp.sqrt(a*(a - 4*D*(D - 1))); E = a/(2*nu)*mp.log(abs((a - nu)*(a - 2*(D - 1) + nu)/((a + nu)*(a - 2*(D - 1) - nu))))
    return pre*mp.e**(-E)
random.seed(3); worst = {'real': (0, None), 'complex': (0, None)}
for i in range(1500):
    D = 1 + 10**random.uniform(-3, 1); C = random.uniform(0, 2); a = 10**random.uniform(-3, 3)
    B = mp.mpf(D) + C; C = mp.mpf(C); a = mp.mpf(a)
    e = abs(kint(B, C, a)/kcf(B, C, a) - 1); k = 'real' if a >= 4*(B - C)*(B - C - 1) else 'complex'
    if e > worst[k][0]: worst[k] = (e, (float(B), float(C), float(a)))
print({k: (mp.nstr(v[0], 3), v[1]) for k, v in worst.items()})
