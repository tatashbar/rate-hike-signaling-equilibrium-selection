"""Symbolic checks of the stretch identities (sympy): with v = w/z on a local-IC separating stretch,
f(v) = D(D-v)/((D+a)-(1+a)v):
 (1) P' = D - f(v) = a D (v-1) / ((1+a)(v-u0)),   u0 = (D+a)/(1+a)
 (2) z dv/dz = f(v) - v = -(v-um)(v-up)/(v-u0)   where um, up are the roots of (1+a)v^2-(2D+a)v+D^2
 (3) f'(v) = -a D (1-D) / ((D+a)-(1+a)v)^2  (f decreasing)
 (4) dP/dv along the stretch = -aD/(1+a) * z (v-1)/((v-um)(v-up))"""
import sympy as sp
v, D, a, z = sp.symbols('v D a z', positive=True)
f = D*(D-v)/((D+a)-(1+a)*v); u0 = (D+a)/(1+a)
sq = sp.sqrt(a*(a+4*D*(1-D))); um = ((2*D+a)-sq)/(2*(1+a)); up = ((2*D+a)+sq)/(2*(1+a))
print('(1)', sp.simplify(D-f - a*D*(v-1)/((1+a)*(v-u0))))
print('(2)', sp.simplify(sp.expand((f-v) + (v-um)*(v-up)/(v-u0)*(1+a)/(1+a))))
print('(2) via quadratic', sp.simplify((f-v) - (-( (1+a)*v**2-(2*D+a)*v+D**2)/((1+a)*(v-u0)))))
print('    roots product/sum ok:', sp.simplify((1+a)*(v-um)*(v-up) - ((1+a)*v**2-(2*D+a)*v+D**2)))
print('(3)', sp.simplify(sp.diff(f, v) + a*D*(1-D)/((D+a)-(1+a)*v)**2))
dPdz = a*D*(v-1)/((1+a)*(v-u0)); dzdv = z/(-(v-um)*(v-up)/(v-u0))
print('(4)', sp.simplify(dPdz*dzdv + a*D/(1+a)*z*(v-1)/((v-um)*(v-up))))
