# Round 5: non-linear stage game L = (H(m)-r)^2 + a(z+G(m)-r)^2. Band lemma and Lemma G' identities.
import sympy as sp
m,r,z,a,y,w=sp.symbols('m r z a y w',real=True)
H=sp.Function('H'); G=sp.Function('G')
L=(H(m)-r)**2+a*(z+G(m)-r)**2
Lr=sp.diff(L,r).subs(z,m); Lm=sp.diff(L,m).subs(z,m)
mp=-Lr/Lm                                   # m'(r) from local IC  L_r + L_m m' = 0
P=H(m)-r; Q=m+G(m)-r
Hp=sp.diff(H(m),m); Gp=sp.diff(G(m),m)
print("m' = (P+aQ)/(H'P+aG'Q):",sp.simplify(mp-(P+a*Q)/(Hp*P+a*Gp*Q))==0)
print("H' m' - 1 = a(H'-G')Q/(H'P+aG'Q):",sp.simplify(Hp*mp-1-a*(Hp-Gp)*Q/(Hp*P+a*Gp*Q))==0)
# single crossing: L_m + G' L_r = 2(H'-G')(H-r) for any z
Lr_z=sp.diff(L,r); Lm_z=sp.diff(L,m)
print("L_m + G' L_r = 2(H'-G')(H-r):",sp.simplify(Lm_z+Gp*Lr_z-2*(Hp-Gp)*(H(m)-r))==0)
# type change at fixed (r,m): L(r,m,z)-L(r,m,y) = 2a int_y^z (w+G(m)-r) dw
print("type change identity:",sp.simplify(L-L.subs(z,y)-2*a*sp.integrate(w+G(m)-r,(w,y,z)))==0)
