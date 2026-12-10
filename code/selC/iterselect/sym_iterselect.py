import sympy as sp
r,m,z,t,B,C,a,w,wL,mL,wR,b,e,p,s,lo,hi,mp,wp,P,x = sp.symbols('r m z t B C a w w_L m_L w_R b e p s lo hi m_p w_p P x', real=True)
D = B - C
L = lambda r,m,z: (B*m-r)**2 + a*(z+C*m-r)**2
F = lambda z,w,m: (D*m-w)**2 + a*(z-w)**2
Xi = lambda w,m: (D*m-w)**2 + a*w**2
chk = {}
chk['netrate L=F_z(r-Cm,m)'] = sp.expand(L(r,m,z) - F(z,r-C*m,m))
chk['eq:affine'] = sp.expand(L(r,m,z) - a*z**2 - (Xi(r-C*m,m) - 2*a*z*(r-C*m)))
# lem:window: Ut(b)=Xi(wL,mL)-2ab wL ; Ut(t)<=Xi(wL,mL)-2at wL ; g_z = Ut(z)-Xi(v,m)+2azv, v=r-Cm
v = r - C*m
gb_minus_gt_lower = (Xi(wL,mL)-2*a*b*wL - Xi(v,m) + 2*a*b*v) - (Xi(wL,mL)-2*a*t*wL - Xi(v,m) + 2*a*t*v)
chk['window left'] = sp.expand(gb_minus_gt_lower - 2*a*(b-t)*(r-C*m-wL))
gb_minus_gt_lower_R = (Xi(wR,b)-2*a*b*wR - Xi(v,m) + 2*a*b*v) - (Xi(wR,b)-2*a*t*wR - Xi(v,m) + 2*a*t*v)
chk['window right'] = sp.expand(gb_minus_gt_lower_R - 2*a*(t-b)*(wR-r+C*m))
# (I3) step: at m^-=(r-wR)/C the net rate is wR and D m^- - wR = P_R - D(b - m^-)
mm = (r-wR)/C
chk['net rate at m-'] = sp.simplify(r - C*mm - wR)
chk['I3 step'] = sp.simplify((D*mm - wR) - ((D*b-wR) - D*(b-mm)))
chk['loss at m- minus U(b)'] = sp.expand(L(r,mm,b) - F(b,wR,b) - ((D*mm-wR)**2 - (D*b-wR)**2))
# (I2) identity, lo=b-e, r=wR+C b
PR = D*b - wR; QR = b - wR
chk['I2 identity: L(wR+Cb,b-e,b)=F_b(wR+Ce,b-e)'] = sp.expand(L(wR+C*b,b-e,b) - F(b,wR+C*e,b-e))
chk['I2 identity'] = sp.expand(F(b,wR+C*e,b-e) - F(b,wR,b) - (B*e*(B*e-2*PR) + a*C*e*(C*e-2*QR)))
chk['I2 factor'] = sp.expand(B*e*(B*e-2*PR) + a*C*e*(C*e-2*QR) - e*((B**2+a*C**2)*e - 2*(B*PR+a*C*QR)))
# bound: P_R=-p, aQ_R=p-s (s>=0 is Up): B P_R + C aQ_R + D p = -C s
chk['I2 bound'] = sp.expand(B*(-p) + C*(p-s) + D*p - (-C*s))
# min_w F_b(w,m)
wst = (D*m + a*b)/(1+a)
chk['argmin F_b(.,m)'] = sp.simplify(sp.diff(F(b,w,m),w).subs(w,wst))
chk['min F_b(.,m)'] = sp.simplify(F(b,wst,m) - a*(b-D*m)**2/(1+a))
u0 = (D+a)/(1+a)
chk['min F_b(.,b)=a(1-D)^2b^2/(1+a), at u0 b'] = sp.simplify(F(b,u0*b,b) - a*(1-D)**2*b**2/(1+a))
chk['b - D mL - (1-D) b = D(b-mL)'] = sp.expand(b - D*mL - (1-D)*b - D*(b-mL))
# jump: roots of F_b(.,b)=U sum to 2 u0 b
U = sp.symbols('U'); sol = sp.solve(sp.Eq(F(b,w,b),U), w)
chk['jump roots sum'] = sp.simplify(sum(sol) - 2*u0*b)
# pool top: wR = wp with F_b(wp,mL)=F_b(wp,b) forces D(mL+b)=2wp when mL != b
chk['pool top wR=wp'] = sp.expand(F(b,wp,mL) - F(b,wp,b) - D*(b-mL)*(2*wp - D*(mL+b)))
chk['P_R at wp=D(mL+b)/2'] = sp.simplify((D*b - D*(mL+b)/2) - D*(b-mL)/2)
# Up: P+aQ=(1+a)(u0 z - w)
chk['P+aQ'] = sp.expand((D*z-w) + a*(z-w) - (1+a)*(u0*z - w))
# end pool, case B identity (fiscal 2.5(a))
chk['top pool case B'] = sp.expand(L(wp+C*hi,hi,hi) - L(wp+C*mp,mp,hi) - D*(hi-mp)*(D*(hi+mp)-2*wp))
chk['u0 - D'] = sp.simplify(u0 - D - a*(1-D)/(1+a))
# J3: g_z(m_z) for separated z with U=F_z(w,z), m_z = z + (r - r_z)/C
rz = w + C*z; mz = z + (r-rz)/C
chk['J3'] = sp.expand(F(z,w,z) - L(r,mz,z) - ((D*z-w)**2 - (D*z-w + D*(r-rz)/C)**2))
# reflection
chk['reflection'] = sp.expand(L(-r,-m,-z) - L(r,m,z))
# Lemma ends / J4(a) gain identity for a separated hi beyond range: g_hi(hi) at r=c_FI hi
chk['F_hi(w_h)-F_hi(u0 hi)'] = sp.expand(F(hi,w,hi) - F(hi,u0*hi,hi) - (1+a)*(w-u0*hi)**2)
chk = {k:(sp.simplify(sp.together(vv)) if vv!=0 else vv) for k,vv in chk.items()}
for k,vv in chk.items(): print('%-50s %s' % (k, vv))
print('factor of F_b(wp,mL)-F_b(wp,b):', sp.factor(F(b,wp,mL) - F(b,wp,b)))
print('all residuals zero:', all(vv==0 for vv in chk.values()))
