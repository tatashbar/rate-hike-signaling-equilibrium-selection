# Interval-arithmetic (Krawczyk) certificate for the rho=0 dynamic model with a true floor.
# Computed model: z=e+nu on [-2,2], density (2-|z|)/4, s=B=1/2, beta=0.99, kappa=0.1, sigma=1.
# Unknowns X=(pib, xb, zeta) with zeta = z_l' + delta the pool cutoff in ORIGINAL type units (zeta in (-2,0)).
# G(z)=(z+2)^2/8, M(z)=(z^2+z^3/3)/4-1/3 on [-2,0] (exact).  delta = beta pib/(kappa(1-s)),
# phi = sigma i_l - xb - sigma pib - delta (shifted floor), zl = zeta - delta, mu' = M/G - delta.
#  F1 = (B mu' - phi)^2 + a (zl - phi)^2 - K zl^2                 (boundary type indifferent: Prop F1, (E))
#  F2 = pib - kappa[ G (B mu' - phi) + (B-c)(-M - delta(1-G)) ]  (mean inflation)
#  F3 = xb  - [ G (mu' - phi) + (1-c)(-M - delta(1-G)) ]          (mean output gap)
# Certified: a unique zero in the box; then, with interval bounds, zl >= phi/c (floor pool admissible), phi in (lo',0),
# zeta in (-2,0), phi > c lo' (so the conventional play is not feasible: Prop floorpool's case c lo < floor),
# and the liftoff jump J = (B-c) zl - (B mu' - phi) > 0.
import sys, sympy as sp
from mpmath import mp, iv, mpf
mp.dps=30; iv.dps=30
pib,xb,ze,il,a=sp.symbols('pib xb ze il a')
beta,kappa,sigma,s=sp.Rational(99,100),sp.Rational(1,10),1,sp.Rational(1,2); B=s
c=((2*B+a)+sp.sqrt(a*(a+4*B*(1-B))))/(2*(1+a)); K=a*(1-c)
G=(ze+2)**2/8; M=(ze**2+ze**3/3)/4-sp.Rational(1,3)
delta=beta*pib/(kappa*(1-s)); phi=sigma*il-xb-sigma*pib-delta; zl=ze-delta; mup=M/G-delta
F=[(B*mup-phi)**2+a*(zl-phi)**2-K*zl**2,
   pib-kappa*(G*(B*mup-phi)+(B-c)*(-M-delta*(1-G))),
   xb-(G*(mup-phi)+(1-c)*(-M-delta*(1-G)))]
X=[pib,xb,ze]
Jm=sp.Matrix(F).jacobian(X)
aux=[zl-phi/c, phi, phi-(-2-delta), (B-c)*zl-(B*mup-phi), ze, zl, phi-c*(-2-delta)]
def mk(expr_list, aval, ilval):
    sub={a:sp.nsimplify(aval), il:sp.nsimplify(ilval)}
    return sp.lambdify(X,[e.subs(sub) for e in expr_list],modules=[{'sqrt':iv.sqrt,'mpf':iv.mpf},'mpmath'])
def krawczyk(aval,ilval,x0,rad):
    f=mk(F,aval,ilval); jf=mk(list(Jm),aval,ilval)
    import mpmath
    xc=[mpf(v) for v in x0]
    # Newton polish in floats (mp)
    ff=sp.lambdify(X,[e.subs({a:sp.nsimplify(aval),il:sp.nsimplify(ilval)}) for e in F],'mpmath')
    jj=sp.lambdify(X,[e.subs({a:sp.nsimplify(aval),il:sp.nsimplify(ilval)}) for e in Jm],'mpmath')
    for _ in range(30):
        Jv=mpmath.matrix(3,3,[*jj(*xc)]) if False else mpmath.matrix([[jj(*xc)[3*i+j] for j in range(3)] for i in range(3)])
        dx=mpmath.lu_solve(Jv,mpmath.matrix(ff(*xc))); xc=[xc[i]-dx[i] for i in range(3)]
    Y=mpmath.inverse(mpmath.matrix([[jj(*xc)[3*i+j] for j in range(3)] for i in range(3)]))
    Xb=[iv.mpf([xc[i]-rad[i],xc[i]+rad[i]]) for i in range(3)]
    fx=f(*[iv.mpf(v) for v in xc]); JX=jf(*Xb)
    Kx=[]
    for i in range(3):
        v=iv.mpf(xc[i])
        for j in range(3): v-= iv.mpf(Y[i,j])*fx[j]
        for j in range(3):
            m=iv.mpf(1 if i==j else 0)
            for k in range(3): m-= iv.mpf(Y[i,k])*JX[3*k+j]
            v+= m*(Xb[j]-iv.mpf(xc[j]))
        Kx.append(v)
    inside=all(Kx[i].a>Xb[i].a and Kx[i].b<Xb[i].b for i in range(3))
    au=mk(aux,aval,ilval)(*Xb)
    return xc,inside,Kx,au
if __name__=='__main__':
    cases=[(1,-0.9,(-0.0119,-0.0012,-0.95)),(1,-1.1,(-0.0047,-0.0005,-1.25)),(1,-1.3,(-0.0013,-0.0001,-1.5)),
           (4,-1.1,(-0.0247,-0.0025,-0.9)),(4,-1.3,(-0.0094,-0.0009,-1.3))]
    for aval,ilval,x0 in cases:
        xc,ins,Kx,au=krawczyk(aval,ilval,x0,[mpf('1e-6')]*3)
        names=['zl-phi/c (>=0)','phi (<0)','phi-lo (>0)','J (sign)','zeta (in (-2,0))','zl (<0)','phi-c lo (>0)']
        print(f"a={aval} i_l={ilval}: point pib={mp.nstr(xc[0],8)} xb={mp.nstr(xc[1],8)} zeta={mp.nstr(xc[2],8)}  Krawczyk inclusion: {ins}")
        for n,v in zip(names,au): print(f"     {n}: [{mp.nstr(v.a,6)}, {mp.nstr(v.b,6)}]")

# ---- added: (a) z_l'<0 is enclosed (aux 'zl'); (b) a=4,i_l=-1.6 certified;
# ---- (c) at each certified point, Psi (the stage indifference in z', at the certified pib,xb boxes) has NO other zero
#      on [t,0): interval subdivision away from z_l', and Psi' bounded away from 0 near z_l'. So the floor-pool stage
#      equilibrium at that floor is unique. Global uniqueness of the dynamic fixed point is NOT claimed.
def psi_only_root(aval,ilval,xc,rad,nsub=4000):
    zp=sp.symbols('zp')
    sub={a:sp.nsimplify(aval),il:sp.nsimplify(ilval)}
    dl=delta.subs(sub); ph=phi.subs(sub)
    Gz=((zp+dl)+2)**2/8; Mz=((zp+dl)**2+(zp+dl)**3/3)/4-sp.Rational(1,3)
    cc=c.subs(sub); KK=K.subs(sub)
    Ps=(B*(Mz/Gz-dl)-ph)**2+sub[a]*(zp-ph)**2-KK*zp**2
    f=sp.lambdify([pib,xb,zp],Ps,modules=[{'sqrt':iv.sqrt,'mpf':iv.mpf},'mpmath'])
    df=sp.lambdify([pib,xb,zp],sp.diff(Ps,zp),modules=[{'sqrt':iv.sqrt,'mpf':iv.mpf},'mpmath'])
    tfun=sp.lambdify([pib,xb],ph/cc,modules=[{'sqrt':iv.sqrt,'mpf':iv.mpf},'mpmath'])
    P=iv.mpf([xc[0]-rad[0],xc[0]+rad[0]]); X=iv.mpf([xc[1]-rad[1],xc[1]+rad[1]])
    zl=xc[2]-mpf(sp.N(dl.subs({pib:xc[0]}),30))
    tlo=mpf(tfun(P,X)._mpi_[0])   # rigorous lower endpoint of t
    eps=mpf('0.02')
    # near region [zl-eps, zl+eps]: derivative must exclude 0
    near=iv.mpf([zl-eps,min(zl+eps,mpf(0))])
    dnear=df(P,X,near)
    if dnear.a<=0<=dnear.b:
        # refine
        ok=True
        for k in range(200):
            seg=iv.mpf([zl-eps+2*eps*k/200, zl-eps+2*eps*(k+1)/200])
            d=df(P,X,seg)
            if d.a<=0<=d.b: ok=False;break
        if not ok: return False,'derivative not separated near root'
    # far regions
    def clear(a0,b0):
        stack=[(a0,b0)]; cnt=0
        while stack:
            u,v=stack.pop(); cnt+=1
            if cnt>200000: return False
            val=f(P,X,iv.mpf([u,v]))
            if val.a>0 or val.b<0: continue
            if v-u<mpf('1e-9'): return False
            m=(u+v)/2; stack+= [(u,m),(m,v)]
        return True
    okL = (zl-eps<=tlo) or clear(tlo, zl-eps)
    okR = clear(zl+eps, mpf('-1e-12')) if zl+eps<0 else True
    return okL and okR, f't>={mp.nstr(tlo,6)}'
if __name__=='__main__':
    print('\n--- added checks ---')
    cases2=[(1,-0.9,(-0.0094,-0.00094,-0.78)),(1,-1.1,(-0.0031,-0.0003,-1.06)),(1,-1.3,(-0.0007,-0.00007,-1.35)),
            (4,-1.1,(-0.023,-0.0023,-0.99)),(4,-1.3,(-0.008,-0.0008,-1.22)),(4,-1.6,(-0.00073,-0.00007,-1.55))]
    for aval,ilval,x0 in cases2:
        rad=[mpf('1e-6')]*3
        xc,ins,Kx,au=krawczyk(aval,ilval,x0,rad)
        J=au[3]; zlb=au[5]; zeb=au[4]
        only,info=psi_only_root(aval,ilval,xc,rad)
        print(f"a={aval} i_l={ilval}: pib={mp.nstr(xc[0],6)} Krawczyk={ins}  J in [{mp.nstr(J.a,4)},{mp.nstr(J.b,4)}]  z_l'<0: {zlb.b<0}  zeta in(-2,0): {zeb.a>-2 and zeb.b<0}  z_l'>=t: {au[0].a>=0}  phi<0: {au[1].b<0}  phi>lo': {au[2].a>0}  phi>c lo': {au[6].a>0}  only root of Psi on [t,0): {only} ({info})")
