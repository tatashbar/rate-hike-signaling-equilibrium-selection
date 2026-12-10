import sys, json; import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); sys.path[:0] = [_HERE, _os.path.join(_HERE, '..')]
from mp_lib import Profile
from iterd1 import test_profile
def cmean_tri(x, y):  # conditional mean of density 1-|z| on [x,y], 0<=x<y
    F = lambda t: t - t*t/2; G = lambda t: t*t/2 - t**3/3
    return (G(y) - G(x))/(F(y) - F(x))
s, beta, kappa, sigma = .5, .99, .1, 1.
def modelC(D, rho):
    psi = kappa*(D/s - 1)/(beta*rho); chi = psi*(1 - beta*rho)/kappa; return s*rho*(chi + sigma*psi)
EX = {
 'noselC (B=1/2,C=3/10,a=1)': (0.2, 0.3, 1.0, [('conv', 0.25), ('pool', 0.35, 0.30), ('branch', 1.0, 'up')]),
 'noselC C=1/10': (0.4, 0.1, 1.0, [('conv', 0.295), ('pool', 0.305, 0.30), ('branch', 1.0, 'up')]),
 'cert pool D=3/4 C=121/792 a=4': (0.75, 121/792, 4.0, [('conv', 0.35), ('pool', 0.3815, cmean_tri(0.35, 0.3815)), ('branch', 1.0, 'up')]),
 'model prior D=73/100 a=4': (0.73, modelC(0.73, .5), 4.0, [('conv', 0.45), ('pool', 0.495, cmean_tri(0.45, 0.495)), ('branch', 1.0, 'up')]),
 'c1 two adjacent pools': (957/1250, 2027/5000, 1247/5000, [('conv', 23/250), ('pool', 599/5000, 1181/10000), ('pool', 1539/10000, 307/2000, 'hi'), ('branch', 1.0, 'up')]),
}
if __name__ != "__main__": EX = {}
res = {}
for name, (D, C, a, pcs) in EX.items():
    print(name, ' D=%.4f C=%.5f a=%g' % (D, C, a))
    try:
        P = Profile(D, C, a, pcs); res[name] = test_profile(P, nz=int(sys.argv[1]) if len(sys.argv) > 1 else 8001)
    except Exception as e: print('  build failed:', e)
json.dump(res, open(_os.path.join(_HERE, 'examples.json'), 'w'), indent=1, default=str)
