"""Exact symbolic checks of the identities used in NLSEL.tex (iterated D1 in the non-linear stage game).
Notation: a response is (gam, kap) = (int G dmu, int K dmu), K = H - G; net rate v = r - gam; Phi_z(w,k) = (k-w)^2 + a(z-w)^2.
Every printed difference must be 0 (or the stated factorization).  Run: cd /tmp && python3 -I <path>/sym_nlsel.py"""
import sympy as sp
r,z,t,a,w,v,b,k,kL,kp,wL,wR,wp,gam,Hb,Gb,eps,s_,x,eK,eG,y,K0,Kz,Kp,wp_,U = sp.symbols(
 'r z t a w v b kappa kappa_L kappa_p w_L w_R w_p gamma H_b G_b epsilon s x e_K e_G y K0 K_z Kprime wprime U', real=True)
Hbar,Gbar = sp.symbols('Hbar Gbar', real=True)
Phi = lambda z,w,k: (k-w)**2 + a*(z-w)**2
Xi  = lambda w,k: (k-w)**2 + a*w**2
L   = lambda r,Hbar,Gbar,z: (Hbar-r)**2 + a*(z+Gbar-r)**2
chk = {}
# 1. net-rate form: L(r,mu,z) = Phi_z(r - Gbar, Hbar - Gbar)
chk['L = Phi_z(r-Gbar, Hbar-Gbar)'] = sp.expand(L(r,Hbar,Gbar,z) - Phi(z,r-Gbar,Hbar-Gbar))
# 2. affine in z: Phi_z(w,k) - a z^2 = Xi(w,k) - 2 a z w
chk['Phi_z - a z^2 affine, slope -2aw'] = sp.expand(Phi(z,w,k) - a*z**2 - (Xi(w,k) - 2*a*z*w))
# 3. type differences do not depend on the response's kappa: L(.,z)-L(.,y) = a[(z-v)^2-(y-v)^2]
chk['type difference indep. of kappa'] = sp.expand(Phi(z,v,k) - Phi(t,v,k) - a*((z-v)**2-(t-v)**2))
# 4. window lemma: Ut(t) <= Xi(wL,kL) - 2 a t wL, equality at b; g_z = Ut(z) - Xi(v,k) + 2 a z v
gb_gt = (Xi(wL,kL)-2*a*b*wL - Xi(v,k) + 2*a*b*v) - (Xi(wL,kL)-2*a*t*wL - Xi(v,k) + 2*a*t*v)
chk['window left'] = sp.expand(gb_gt - 2*a*(b-t)*(v-wL))
gb_gt = (Xi(wR,k)-2*a*b*wR - Xi(v,kp) + 2*a*b*v) - (Xi(wR,k)-2*a*t*wR - Xi(v,kp) + 2*a*t*v)
chk['window right'] = sp.expand(gb_gt - 2*a*(t-b)*(wR-v))
# 5. fact (ii): Phi_z(w,K) = a Delta^2/(1+a) + (1+a)(w - wFI)^2, Delta = z - K, wFI = (K + a z)/(1+a)
wFI = (Kz + a*z)/(1+a)
chk['fact (ii)'] = sp.simplify(Phi(z,w,Kz) - (a*(z-Kz)**2/(1+a) + (1+a)*(w-wFI)**2))
chk['min_w Phi_z(w,k) = a(z-k)^2/(1+a)'] = sp.simplify(Phi(z,(k+a*z)/(1+a),k) - a*(z-k)**2/(1+a))
chk['argmin'] = sp.simplify(sp.diff(Phi(z,w,k),w).subs(w,(k+a*z)/(1+a)))
chk['wFI - K = a Delta/(1+a)'] = sp.simplify(wFI - Kz - a*(z-Kz)/(1+a))
chk['z - wFI = Delta/(1+a)'] = sp.simplify(z - wFI - (z-Kz)/(1+a))
# P + aQ = (1+a)(wFI - w) with P = K - w, Q = z - w
chk['P+aQ'] = sp.expand((Kz-w) + a*(z-w) - (1+a)*(wFI-w))
# 6. first-order condition of z' -> Phi_z(w(z'),K(z')) at z'=z: 2 P K' - 2 w'(P + aQ)
zz = sp.symbols('zz', real=True); wf = sp.Function('w'); Kf = sp.Function('K')
foc = sp.diff(Phi(z,wf(zz),Kf(zz)),zz).subs(zz,z).doit()
P = Kf(z)-wf(z); Q = z-wf(z)
chk['FOC = 2 P K_prime - 2 w_prime (P+aQ)'] = sp.simplify(foc - (2*P*sp.Derivative(Kf(z),z) - 2*sp.Derivative(wf(z),z)*(P+a*Q)))
# 7. jump: roots of Phi_b(.,K_b) = U sum to 2 wFI(b)
Kb = sp.symbols('K_b', real=True)
sol = sp.solve(sp.Eq(Phi(b,w,Kb),U), w)
chk['jump roots sum = 2 wFI(b)'] = sp.simplify(sum(sol) - 2*(Kb+a*b)/(1+a))
# jump width when w_L <= K_b: w_R - wFI = wFI - w_L >= wFI - K_b = a Delta(b)/(1+a)
chk['wFI(b) - K_b = a(b-K_b)/(1+a)'] = sp.simplify((Kb+a*b)/(1+a) - Kb - a*(b-Kb)/(1+a))
# 8. pool top: Phi_b(w,kL) - Phi_b(w,K_b) = (kL-K_b)(kL+K_b-2w)
chk['pool top factor'] = sp.expand(Phi(b,w,kL) - Phi(b,w,Kb) - (kL-Kb)*(kL+Kb-2*w))
chk['P_R at w=(K_b+kL)/2'] = sp.simplify((Kb - (Kb+kL)/2) - (Kb-kL)/2)
# 9. Updel decomposition: Phi_t(v,k) = Phi_t(v,K_t) + (k-v)^2 - (K_t-v)^2
chk['Updel decomposition'] = sp.expand(Phi(t,v,k) - (Phi(t,v,Kz) + (k-v)**2 - (Kz-v)**2))
# 10. (I2): r = r(b+) - eps = w_R + G_b - eps; at the belief lo the net rate is w_R + x, x = e_G - eps,
#     kappa = K_b - e_K; e_H = e_K + e_G.  f = Phi_b(w_R + x, K_b - e_K) - Phi_b(w_R, K_b)
PR = Kb - wR; QR = b - wR; eH = eK + eG; xx = eG - eps
f = Phi(b,wR+xx,Kb-eK) - Phi(b,wR,Kb)
chk['I2 identity'] = sp.expand(f - ((eK+xx)*(eK+xx-2*PR) + a*xx*(xx-2*QR)))
# with s = -(P_R + a Q_R) >= 0 (Up at b+):  f = (e_H-eps)^2 + a x^2 - 2 P_R e_K + 2 x s
sU = -(PR + a*QR)
chk['I2 sum of nonnegative terms'] = sp.expand(f - ((eH-eps)**2 + a*xx**2 - 2*PR*eK + 2*xx*sU))
# 11. round 2 / segment step: for kappa <= K_b <= w_R <= v:
#     Phi_b(v,k) - Phi_b(w_R,K_b) = [(k-v)^2-(K_b-v)^2] + (1+a)[(v-wFI)^2-(w_R-wFI)^2]
wFIb = (Kb+a*b)/(1+a)
chk['round-2 decomposition'] = sp.expand(Phi(b,v,k) - Phi(b,wR,Kb) - (((k-v)**2-(Kb-v)**2) + (1+a)*((v-wFIb)**2-(wR-wFIb)**2)))
# 12. Case 1 at hi (Delta(hi) >= 0): Phi_hi(wFI, K_hi) = a Delta^2/(1+a); and second branch
Kh,hi = sp.symbols('K_hi hi', real=True)
chk['case 1 second branch'] = sp.expand(Phi(hi,wp,Kh) - Phi(hi,wp,kp) - (Kh-kp)*(Kh+kp-2*wp))
# 13. reflection: H~(m) = -H(-m), G~(m) = -G(-m): L(-r, -Hbar, -Gbar, -z) = L(r,Hbar,Gbar,z)
chk['reflection'] = sp.expand(L(-r,-Hbar,-Gbar,-z) - L(r,Hbar,Gbar,z))
# 14. local IC in r: r' = psi/phi with phi = P + aQ, psi = H'P + aG'Q (P = H - r, Q = z + G - r), and
#     r' - G' = K' P/(P + aQ): so r' >= G' on Up and on Low
Hp,Gp,Hm,Gm,rr = sp.symbols('Hp Gp H G rr', real=True)
PP = Hm - rr; QQ = z + Gm - rr
chk["r' - G' = K' P/(P+aQ)"] = sp.simplify((Hp*PP + a*Gp*QQ)/(PP + a*QQ) - Gp - (Hp-Gp)*PP/(PP+a*QQ))
# 15. on the line gamma = gamma^- = r - w_R the net rate is w_R:  g_b = Phi_b(w_R,K_b) - Phi_b(w_R,k) = P_R^2 - (k - w_R)^2
chk['g_b on the line gamma^-'] = sp.expand((Phi(b,wR,Kb) - Phi(b,wR,k)) - ((Kb-wR)**2 - (k-wR)**2))
# 16. own belief at r = r(b+) - eps: g_b(c(b)) = Phi_b(w_R,K_b) - Phi_b(w_R-eps,K_b) = eps (2(1+a)(w_R - wFI) - (1+a) eps)
chk['g_b(c(b)) at r(b+)-eps'] = sp.expand((Phi(b,wR,Kb) - Phi(b,wR-eps,Kb)) - eps*(2*(1+a)*(wR-wFIb) - (1+a)*eps))
# 17. local IC as an ODE for w: from K'P = w'(P+aQ), w' = K'(w-K)/((1+a)(w-wFI)); and (w-K) - (w-wFI) = a Delta/(1+a)
Kz_, wz_, zz_, Kp_ = sp.symbols('K w zz Kp', real=True)
wfi_ = (Kz_ + a*zz_)/(1+a)
chk["w' from the FOC"] = sp.simplify(Kp_*(Kz_-wz_)/((Kz_-wz_) + a*(zz_-wz_)) - Kp_*(wz_-Kz_)/((1+a)*(wz_-wfi_)))
chk['(w-K)-(w-wFI) = a Delta/(1+a)'] = sp.simplify((wz_-Kz_) - (wz_-wfi_) - a*(zz_-Kz_)/(1+a))
# 18. Case 1, first branch: Phi_hi(wFI(hi),K_hi) = a (hi-K_hi)^2/(1+a) and min_w Phi_hi(w,kp) = a (hi-kp)^2/(1+a)
chk['case 1 first branch'] = sp.simplify(Phi(hi,(Kh+a*hi)/(1+a),Kh) - a*(hi-Kh)**2/(1+a)) + sp.simplify(Phi(hi,(kp+a*hi)/(1+a),kp) - a*(hi-kp)**2/(1+a))
for kk,vv in chk.items(): print('%-48s %s' % (kk, sp.simplify(vv)))
assert all(sp.simplify(vv)==0 for vv in chk.values())
print('all differences are 0')
