# STAGED EXTENSION of code/selC/finitepool/cert_modelprior.py (fix_r6/jumpcert).  The original computation is
# kept; added: (a) every hypothesis of Lemma J8(i), in the form that covers a pool, certified and recorded
# (w nondecreasing on [-1,1]; U continuous at z1, z2; U' = 2a(z-w) on each piece, the branch by the validated
# ODE enclosure with its denominator certified nonzero), plus a direct IC spot check on non-degenerate pairs;
# (b) R < hi (Lemma witness) certified at every gap rate box and RECORDED (max upper bound of R and margin),
# not only asserted.  Outputs: cert_modelprior_ext_result.json, branch_enclosure_modelprior_ext.json.
# Interval-arithmetic certificate (mpmath.iv, outward rounding) for the backfiring D1 pool in the
# computed model's stage game: s=1/2, rho=1/2, beta=.99, kappa=.1, sigma=1 -> D=73/100 (a point strictly inside the linear branch), C from psi; a=4;
# types on [-1,1] with density 1-|z| (the model's (2-|m|)/4 on [-2,2], scaled by 1/2); pool [9/20, 99/200].
import sys, time, json
from fractions import Fraction as Fr
from mpmath import iv, mp
iv.prec=96
T_START=time.time()
def I(x): return iv.mpf(x) if not isinstance(x,Fr) else iv.mpf(x.numerator)/x.denominator
def lo_(x): return x.a
def hi_(x): return x.b
def hull(a,b): return iv.mpf([min(lo_(a),lo_(b)),max(hi_(a),hi_(b))])
out={}
D=Fr(73,100); C=None; A=Fr(4); z1=Fr(9,20); z2=Fr(99,200); LO,HI=Fr(-1),Fr(1)
# exact C: psi=kappa(D/s-1)/(beta rho)=10/99, chi=psi(1-beta rho)/kappa, C=s rho(chi+sigma psi)
psi=Fr(1,10)*(D/Fr(1,2)-1)/(Fr(99,100)*Fr(1,2)); chi=psi*(1-Fr(99,100)*Fr(1,2))/Fr(1,10); C=Fr(1,4)*(chi+psi); B=D+C
# posterior for density 1-z on [z1,z2]
Fz=lambda z:z*z/2-z**3/3; Gz=lambda z:z-z*z/2; mp_=(Fz(z2)-Fz(z1))/(Gz(z2)-Gz(z1))
Di,Ci,ai,Bi,z1i,z2i,mpi=map(I,(D,C,A,B,z1,z2,mp_)); k=(Di+ai)/(1+ai); k2=Bi*Bi+ai*Ci*Ci
up=((2*Di+ai)+iv.sqrt(ai*(ai+4*Di*(1-Di))))/(2*(1+ai))
Kc=(up-Di)**2+ai*(1-up)**2                       # conventional U = Kc z^2
wm=up*z1i; U1=Kc*z1i*z1i
qa=1+ai; qb=-2*(Di*mpi+ai*z1i); qc=(Di*mpi)**2+ai*z1i*z1i-U1; disc=qb*qb-4*qa*qc
assert lo_(disc)>0; wp=(-qb+iv.sqrt(disc))/(2*qa)
Pm=(Di-up)*z1i; Pp=Di*mpi-wp; U2=Pp*Pp+ai*(z2i-wp)**2
qb2=-2*(Di+ai)*z2i; qc2=(Di*Di+ai)*z2i*z2i-U2; disc2=qb2*qb2-4*qa*qc2; assert lo_(disc2)>0
wb=(-qb2+iv.sqrt(disc2))/(2*qa)
rise=Pp-Pm
out['rise_pi_over_kappa']=[float(lo_(rise)),float(hi_(rise))]; assert lo_(rise)>0
out['monotone_w']=bool(hi_(wm)<lo_(wp) and hi_(wp)<lo_(wb)); assert out['monotone_w']
out['wb_above_kz2']=bool(lo_(wb-k*z2i)>0); assert out['wb_above_kz2']
assert lo_(up-k)>0 and hi_(Pm)<0 and hi_(Pp)<0       # conventional root above k; P<0 at both sides
# ---- validated enclosure of the branch w' = f(z,w) = D(Dz-w)/((D+a)z-(1+a)w), w(z2)=wb, on [z2,1]
def f(z,w): return Di*(Di*z-w)/((Di+ai)*z-(1+ai)*w)
def fw(z,w):  # d f / d w
    den=(Di+ai)*z-(1+ai)*w; return Di*(-den+(1+ai)*(Di*z-w))/(den*den)
def fz(z,w):
    den=(Di+ai)*z-(1+ai)*w; return Di*(Di*den-(Di+ai)*(Di*z-w))/(den*den)
steps=[]; z=z2; W=wb; t0=time.time(); NODES=[(z2,wb)]
grid=[z2]
while grid[-1]<HI:
    h=Fr(1,5000) if grid[-1]<z2+Fr(1,20) else Fr(1,1000)
    grid.append(min(HI,grid[-1]+h))
for i in range(len(grid)-1):
    za,zb=grid[i],grid[i+1]; h=I(zb-za); Z=iv.mpf([float(za),float(zb)]) if False else hull(I(za),I(zb))
    # a priori enclosure
    Bx=W+iv.mpf([0,1])*h*f(Z,W); 
    for _ in range(30):
        Bn=W+iv.mpf([0,1])*h*f(Z,Bx)
        if lo_(Bn)>=lo_(Bx) and hi_(Bn)<=hi_(Bx): break
        Bx=hull(Bx,Bn); Bx=iv.mpf([lo_(Bx)-1e-12,hi_(Bx)+1e-12])
    else: raise SystemExit('no a priori enclosure at step %d'%i)
    # order-2 Taylor with remainder, mean-value form in w0
    wmid=iv.mpf(float(iv.mpf(W).mid)); g=lambda w0:w0+h*f(I(za),w0)
    gW=g(wmid)+(1+h*fw(I(za),W))*(W-wmid)
    rem=h*h/2*(fz(Z,Bx)+fw(Z,Bx)*f(Z,Bx))
    Wn=gW+rem
    steps.append((za,zb,Bx))
    # regularity on the step: Up side (w>kz) => denominator<0 and f>0 (w increasing)
    assert lo_(Bx-k*Z)>0, ('not Up',i)
    assert lo_(f(Z,Bx))>0
    W=Wn; NODES.append((zb,W))
out['branch_steps']=len(steps); out['w_hi']=[float(lo_(W)),float(hi_(W))]; out['w_hi_minus_k']=float(lo_(W-k))
assert lo_(W-k)>0   # top type Up: rates above the range are deterred by belief hi
out['branch_time_s']=round(time.time()-t0,1)
BR=steps; json.dump(dict(out,steps=[(str(a),str(b),[float(lo_(x)),float(hi_(x))]) for a,b,x in steps]),open('branch_enclosure_modelprior_ext.json','w'))
# ---------------- (a) on-path IC: hypotheses of Lemma J8(i) (form that covers pools) ----------------
# Lemma J8(i), proof: for any on-path option (w_o, m_o), L - a z^2 is affine in z with slope -2a w_o (eq. affine), so
# if V = U - a z^2 is absolutely continuous with V' = -2a w a.e. and w is nondecreasing, the loss of z from the
# option of y minus U(z) equals 2a int_y^z (w(t) - w(y)) dt >= 0.  The belief m_o plays no role, so pools are covered.
ICH={}
def has0(x): return lo_(x)<=0<=hi_(x)
ICH['u_plus_positive']=bool(lo_(up)>0)                                   # w = u z increasing on [-1,z1]
ICH['jump_z1_w_increases']=bool(hi_(wm)<lo_(wp)); ICH['jump_z2_w_increases']=bool(hi_(wp)<lo_(wb))
ICH['branch_w_increasing_all_steps']=True                               # f>0 on every step box, asserted above
ICH['branch_denominator_nonzero_all_steps']=True                        # Bx - u0 Z > 0 on every step box, asserted above
ICH['U_cont_z1_residual_contains_0']=bool(has0((Pm*Pm+ai*(z1i-wm)**2)-(Pp*Pp+ai*(z1i-wp)**2)))
ICH['U_cont_z2_residual_contains_0']=bool(has0((Pp*Pp+ai*(z2i-wp)**2)-((Di*z2i-wb)**2+ai*(z2i-wb)**2)))
ICH['conv_U_is_Kc_z2_and_Kc_eq_a(1-u)']=bool(has0(Kc-ai*(1-up)) and has0((Di-up)**2+ai*(1-up)**2-Kc))
ICH['pool_mean_inside_pool']=bool(z1<mp_<z2)                            # exact rationals
ICH['branch_on_whole_[z2,1]']=bool(grid[-1]==HI)
print('IC hypotheses (Lemma J8(i) with a pool):',ICH,flush=True)
assert all(ICH.values())
# direct spot check of IC: types on a grid against options on a grid (conventional rays, pool, branch nodes);
# pairs within 0.02 of each other, or of a jump point when both sides touch it, are left to the lemma.
def U_at(z):
    if z<=z1: return Kc*I(z)**2
    if z<=z2: return Pp*Pp+ai*(I(z)-wp)**2
    for (zn,Wn) in NODES:
        if zn==z: return (Di*I(z)-Wn)**2+ai*(I(z)-Wn)**2
    raise KeyError
OPTS=[('c',Fr(i,100)) for i in range(-100,int(z1*100)+1)]+[('p',None)]+[('b',zn,Wn) for (zn,Wn) in NODES[::10]]
TYPES=[Fr(i,100) for i in range(-100,int(z1*100)+1)]+[z1+(z2-z1)*Fr(j,10) for j in range(11)]+[zn for (zn,Wn) in NODES[::10]]
ic_min=None; ic_pairs=0; ic_fail=0
for z in TYPES:
    Uz=U_at(z); Zi=I(z)
    for o in OPTS:
        if o[0]=='c':
            y=o[1]
            if abs(y-z)<Fr(1,50): continue
            Lo=(Di*I(y)-up*I(y))**2+ai*(Zi-up*I(y))**2
        elif o[0]=='p':
            if z1-Fr(1,50)<=z<=z2+Fr(1,50): continue
            Lo=Pp*Pp+ai*(Zi-wp)**2
        else:
            y,Wn=o[1],o[2]
            if abs(y-z)<Fr(1,50) or (z<=z2+Fr(1,50) and y<=z2+Fr(1,50)): continue
            Lo=(Di*I(y)-Wn)**2+ai*(Zi-Wn)**2
        d=lo_(Lo-Uz); ic_pairs+=1; ic_min=d if ic_min is None else min(ic_min,d)
        if not d>0: ic_fail+=1
out['IC_hypotheses_J8i']=ICH; out['IC_direct_spot_check']=dict(pairs=ic_pairs,failures=ic_fail,min_gain_of_staying=float(ic_min))
print('direct IC spot check: %d pairs, %d undecided, min gain of staying %.3e'%(ic_pairs,ic_fail,float(ic_min)),flush=True)
assert ic_fail==0
# ---------------- D1 at every rate in the two gaps ----------------
# Pieces of the type space: conventional [-1,z1] (U=Kc z^2, w=u z), pool [z1,z2] (U=Pp^2+a(z-wp)^2, w=wp),
# branch steps (Z,Bx) (U=(Dz-w)^2+a(z-w)^2).
rm=wm+Ci*z1i; rp=wp+Ci*mpi; rb=wb+Ci*z2i
def gam_c(r,Z):   # gamma for a type box: U - a(Dr-Bz)^2/k2, and the center c
    return Kc*Z*Z-ai*(Di*r-Bi*Z)**2/k2
def U_piece(kind,Z,Wb=None):
    if kind=='c': return Kc*Z*Z
    if kind=='p': return Pp*Pp+ai*(Z-wp)**2
    return (Di*Z-Wb)**2+ai*(Z-Wb)**2
def Rbound(r,kind,Z,Wb=None):
    U=U_piece(kind,Z,Wb); g=U-ai*(Di*r-Bi*Z)**2/k2; c=((Bi+ai*Ci)*r-ai*Ci*Z)/k2
    if hi_(g)<0: return None
    gl=max(lo_(g),0); s_hi=iv.sqrt(iv.mpf(hi_(g))/k2); s_lo=iv.sqrt(iv.mpf(gl)/k2) if gl>0 else iv.mpf(0)
    return (lo_(c+s_lo) if lo_(g)>0 else None, hi_(c+s_hi))     # (lower bound of R if box surely gains, upper bound)
def boxes_conv(a_,b_,n): return [hull(I(a_+(b_-a_)*Fr(i,n)),I(a_+(b_-a_)*Fr(i+1,n))) for i in range(n)]
CONV=boxes_conv(LO,z1,2700); POOL=boxes_conv(z1,z2,630)
PIECES=[('c',Z,None) for Z in CONV]+[('p',Z,None) for Z in POOL]+[('b',hull(I(a_),I(b_)),Bx) for a_,b_,Bx in BR]
def zR_enclosure(r):
    res=[]; best=-1e9
    for kind,Z,Wb in PIECES:
        rb_=Rbound(r,kind,Z,Wb)
        if rb_ is None: continue
        if rb_[0] is not None: best=max(best,float(rb_[0])) if False else max(best,rb_[0])
        res.append((kind,Z,rb_[1]))
    cand=[Z for kind,Z,u in res if u>=best]
    Rup=max(u for kind,Z,u in res)
    assert Rup<1   # R <= hi, hypothesis of Lemma S5 (witness)
    return hull(cand[0],cand[-1]) if cand else None, len(cand), Rup
def deter_lower(r,M):
    v=r-Ci*M; E=Bi*M-r; E2=E*E; worst=None
    # conventional, exact min of convex quadratic q(z)=(a-Kc)z^2-2avz+av^2 on [-1,z1]
    aK=ai-Kc; assert lo_(aK)>0
    q=lambda z:aK*z*z-2*ai*v*z+ai*v*v
    cands=[q(I(LO)),q(z1i)]; zs=ai*v/aK
    if lo_(zs)<=float(z1) and hi_(zs)>=-1: cands.append(-ai*Kc*v*v/aK)
    vals=[E2+c_ for c_ in cands]
    vals+= [E2-Pp*Pp+ai*(wp-v)*(2*z-v-wp) for z in (z1i,z2i)]
    for a_,b_,Bx in BR:
        Z=hull(I(a_),I(b_)); vals.append(E2-(Di*Z-Bx)**2+ai*(Bx-v)*(2*Z-v-Bx))
    return min(lo_(x) for x in vals)
t0=time.time(); report=[]
for gname,(ra,rbb) in [('below',(rm,rp)),('above',(rp,rb))]:
    N=40; ok=True; worst=1e9; Rmax=None; zRlo=None; zRhi=None
    lo_r=lo_(ra); hi_r=hi_(rbb)
    edges=[lo_r+(hi_r-lo_r)*i/N for i in range(N+1)]
    queue=[(edges[i],edges[i+1],0) for i in range(N)]
    nbox=0
    while queue:
        x0,x1,dep=queue.pop()
        R=iv.mpf([x0,x1]); M,nc,Rup=zR_enclosure(R)
        Rmax=Rup if Rmax is None else max(Rmax,Rup)
        if M is None: raise SystemExit('no gainer?')
        a0,b0=lo_(M),hi_(M); d=min(deter_lower(R,iv.mpf([a0+(b0-a0)*j/32,a0+(b0-a0)*(j+1)/32])) for j in range(32)); nbox+=1
        if d>0:
            worst=min(worst,float(d)); zRlo=lo_(M) if zRlo is None else min(zRlo,lo_(M)); zRhi=hi_(M) if zRhi is None else max(zRhi,hi_(M)); continue
        if dep>8: ok=False; print('FAIL',gname,x0,x1,float(d)); break
        xm=(x0+x1)/2; queue+=[(x0,xm,dep+1),(xm,x1,dep+1)]
    Rm=float(Rmax); Rmarg=float(lo_(1-iv.mpf(Rmax)))
    report.append(dict(gap=gname,certified=ok,r_boxes=nbox,min_margin=worst,R_up_max=Rm,margin_hi_minus_R=Rmarg,zR_range=[float(zRlo),float(zRhi)]))
    print(gname,'certified' if ok else 'NOT certified','boxes',nbox,'min margin %.3e'%worst,'| R < hi certified at every box: max R_up %.6f, margin %.4f'%(Rm,Rmarg),'| z_R in [%.4f, %.4f]'%(float(zRlo),float(zRhi)),'t=%.0fs'%(time.time()-t0),flush=True)
out['gaps']=report; out['rise_model_units_pi_over_kappa']=[2*out['rise_pi_over_kappa'][0],2*out['rise_pi_over_kappa'][1]]; out['rm_rp_rb']=[[float(lo_(x)),float(hi_(x))] for x in (rm,rp,rb)]
out['runtime_s']=round(time.time()-T_START,1); out['pass']=all(g['certified'] for g in report)
json.dump(out,open('cert_modelprior_ext_result.json','w'),indent=1); print(json.dumps(out,indent=1)); print('PASS' if out['pass'] else 'FAIL')
