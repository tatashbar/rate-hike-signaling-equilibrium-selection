import sympy as sp
B,C,a,z,m,w,r,v,hi,mp,wp,eps,s,t,mu=sp.symbols('B C a z m w r v hi m_p w_p epsilon s t mu',real=True)
D=B-C; u0=(D+a)/(1+a); kap=B**2+a*C**2
def L(r,m,z): return (D*m-(r-C*m))**2+a*(z-(r-C*m))**2      # net-rate form, Lemma netrate
def Phi(z,w,m): return (D*m-w)**2+a*(z-w)**2
def F(z,w): return Phi(z,w,z)
res={}
# L in original coordinates: (Bm-r)^2 + a(z+Cm-r)^2
res['netrate form']=sp.expand(L(r,m,z)-((B*m-r)**2+a*(z+C*m-r)**2))
res['F decomposition']=sp.simplify(F(z,w)-(a*(1-D)**2*z**2/(1+a)+(1+a)*(w-u0*z)**2))
res['min_w Phi']=sp.simplify(Phi(z,(D*m+a*z)/(1+a),m)-a*(z-D*m)**2/(1+a))
# struct (c),(d)
mm,mpl,mus=sp.symbols('m_minus m_plus mu_star',real=True)
wt=D*(mm+mpl)/2
res['twin P+']=sp.simplify((D*mpl-wt)-D*(mpl-mm)/2); res['twin P-']=sp.simplify((D*mm-wt)+D*(mpl-mm)/2)
wd=D*(mus+mp)/2
res['struct(d) P_p']=sp.simplify((D*mp-wd)-D*(mp-mus)/2); res['struct(d) -P_p']=sp.simplify((D*mus-wd)+(D*mp-wd))
# Step 3 (iii) display
lhs=Phi(hi,v,m)-Phi(hi,wp,mp)
rhs=F(hi,v)-F(hi,wp)+D*(hi-m)*(2*v-D*(m+hi))-D*(hi-mp)*(2*wp-D*(mp+hi))
res['Step3(iii) display']=sp.expand(lhs-rhs)
# gainG extra step: F_z(v) < a(1-D)^2 z^2 iff |v-u0 z| < (u0-D) z
res['gainG interval radius^2']=sp.simplify((a*(1-D)**2*z**2-a*(1-D)**2*z**2/(1+a))/(1+a)-((u0-D)*z)**2)
# toppool
Pp=D*mp-wp; tau=hi-wp
r_=wp+C*mp+eps
res['g_hi(m_p)']=sp.expand((Phi(hi,wp,mp))-L(r_,mp,hi)-(2*eps*(Pp+a*tau)-(1+a)*eps**2))
mstar=mp+eps/C
res['g_hi(m*)']=sp.simplify(Phi(hi,wp,mp)-L(r_,mstar,hi)-(Pp**2-(Pp+D*eps/C)**2))
res['P_p+a tau bound at w_p=u0 hi']=sp.simplify((D*mp+a*hi-(1+a)*u0*hi)-D*(mp-hi))
res['(T) expansion']=sp.expand(L(wp+C*mp,hi,hi)-Phi(hi,wp,mp)-(hi-mp)*(2*B*Pp+2*a*C*tau+kap*(hi-mp)))
T=B*Pp+a*C*tau+kap/2*(hi-mp)
res['T slope in w_p']=sp.simplify(sp.diff(T,wp)+(B+a*C))
res['T at m_p=hi, w_p=u0 hi']=sp.simplify(T.subs({wp:u0*hi,mp:hi})+a*D*(1-D)*hi/(1+a))
T0expr=B**2+a*C**2+2*a*C*(1-u0)-2*B*u0
res['T at m_p=0 = hi*T0/2']=sp.simplify(T.subs({wp:u0*hi,mp:0})-hi*T0expr/2)
res['T0 closed form (1+a)C^2-D(2u0-D)']=sp.simplify(T0expr*(1+a)/(1+a) - ((1+a)*C**2-D*(2*u0-D)))
# (A) Case 1 / CHECKS_50 Q1: top pool, belief hi, net rate w_p
res['Case1 identity']=sp.expand(Phi(hi,wp,hi)-Phi(hi,wp,mp)-D*(hi-mp)*(D*(hi+mp)-2*wp))
res['Case1 positivity decomposition']=sp.simplify((2*u0*hi-D*(hi+mp))-(2*(u0-D)*hi+D*(hi-mp)))
# Case 1, w_p<u0 hi: L(c_FI hi, hi, hi)=F_hi(u0 hi)
res['Case1A L(cFI hi)']=sp.simplify(L((C+u0)*hi,hi,hi)-a*(1-D)**2*hi**2/(1+a))
# Lemma del
mprime,wprime=sp.symbols('mprime wprime',real=True)
phi=lambda vv,mm_: (D*mm_-vv)**2+a*(t-vv)**2
res['del identity']=sp.expand(phi(v,m)-phi(v,mprime)-D*(m-mprime)*(D*(m+mprime)-2*v))
res['del argmin']=sp.solve(sp.diff(phi(v,mprime),v),v)[0]-(D*mprime+a*t)/(1+a)
res["Up' separated <=> w>=u0 t"]=sp.simplify(((1+a)*w-D*t-a*t)-(1+a)*(w-u0*t))
# notouch
wm,wpl,mmn,mpn=sp.symbols('w_m w_pl m_mn m_pn',real=True)
indiff=Phi(t,wm,mmn)-Phi(t,wpl,mpn)
delta=wpl-wm; dm=mpn-mmn; Pm=D*mmn-wm; Ppl=D*mpn-wpl
em=u0*s-wm; ep=u0*s-wpl
beta=(1+a)*(em+ep)-(D*(s-mmn)+D*(s-mpn)+2*a*(s-t))
res['notouch: indiff <=> delta*beta = D dm (P-+P+)']=sp.simplify(sp.expand(indiff - (delta*beta - D*dm*(Pm+Ppl))))
res['notouch: (1+a)u0=D+a']=sp.simplify((1+a)*u0-(D+a))
# separated ODE: w' = D(w-Dz)/((1+a)(w-u0 z)) equals DP/(P+aQ)
P=D*z-w; Q=z-w
res['ODE form']=sp.simplify(D*P/(P+a*Q)-D*(w-D*z)/((1+a)*(w-u0*z)))
# oneround identity
res['oneround L diff']=sp.expand(L(r,m,z)-L(r,m,t)-a*(z-t)*(z+t-2*(r-C*m)))
# D - u0, 1-u0
res['D-u0']=sp.simplify(D-u0+a*(1-D)/(1+a)); res['1-u0']=sp.simplify(1-u0-(1-D)/(1+a))
res['u0-D positive form']=sp.simplify(u0-D-a*(1-D)/(1+a))
for k,val in res.items(): print(f'{k:45s} residual = {sp.simplify(val)}')
