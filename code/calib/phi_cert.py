"""Certify Phi < 1 on the calibration box, which is equivalent to q(D) increasing on (s, D_M] (see qmono.tex).
Phi = beta rho [R + (D-s) R'] - (k1/s) (D-s)^2 R',  k1 = (1-rho)(1-beta rho) - rho sigma kappa,
R = (u-D)/(1-D) on the conventional root. Phi increases in sigma*kappa (R' >= 0), so sigma*kappa = SK_MAX is the worst case.
Variables: s in [S0,S1], rho in [P0,P1], log10 a in [LA0,LA1], u (the root) = 1 - 10^(-tu), tu in [-log10 0.95, 12]; D = u - sqrt(a u (1-u)).
Interval arithmetic with outward rounding (math.nextafter); branch and bound, boxes with D outside (s, D_M] are discarded.
Run: python3 -I phi_cert.py [SK_MAX] > phi_cert.out"""
import sys, math, time
sys.dont_write_bytecode=True
nx=math.nextafter; INF=math.inf
def lo_(x): return nx(x,-INF)
def hi_(x): return nx(x,INF)
class I:
    __slots__=('a','b')
    def __init__(s,a,b=None): s.a=a; s.b=a if b is None else b
    def __add__(s,o): o=o if isinstance(o,I) else I(o); return I(lo_(s.a+o.a),hi_(s.b+o.b))
    __radd__=__add__
    def __neg__(s): return I(-s.b,-s.a)
    def __sub__(s,o): o=o if isinstance(o,I) else I(o); return I(lo_(s.a-o.b),hi_(s.b-o.a))
    def __rsub__(s,o): return I(o)-s
    def __mul__(s,o):
        o=o if isinstance(o,I) else I(o); p=[s.a*o.a,s.a*o.b,s.b*o.a,s.b*o.b]; return I(lo_(min(p)),hi_(max(p)))
    __rmul__=__mul__
    def __truediv__(s,o):
        o=o if isinstance(o,I) else I(o)
        if o.a<=0<=o.b: return I(-INF,INF)
        return s*I(lo_(1/o.b),hi_(1/o.a))
    def __rtruediv__(s,o): return I(o)/s
def isqrt(x): return I(lo_(math.sqrt(max(x.a,0.0))),hi_(math.sqrt(max(x.b,0.0))))
def ipow10(x): return I(lo_(10**x.a)*(1-1e-15),hi_(10**x.b)*(1+1e-15))
B=0.99
def evaluate(s,r,la,tu):
    a=ipow10(la); om=ipow10(-tu); u=1-om   # om = 1-u, kept as its own interval
    g=isqrt(a*u*om); D=u-g
    DM=1-r*(1-s)
    if D.b<=s.a or D.a>DM.b: return None          # outside (s, D_M]
    br=B*r; k1=(1-r)*(1-br)-r*SK
    h=isqrt(om/(a*u)); R=1/(1+h)
    dRdu=1/((1+h)*(1+h)*2*h*a*u*u)
    dDdu=1-a*(1-2*u)/(2*g)
    if dDdu.a<=0: return I(-INF,INF)
    Rp=dRdu/dDdu
    Ds=D-s
    if Ds.a<0: Ds=I(0.0,Ds.b)
    return br*(R+Ds*Rp)-(k1/s)*Ds*Ds*Rp
SK=float(sys.argv[1]) if len(sys.argv)>1 else 0.17
WIDE=len(sys.argv)>2
box0=[(0.01,0.99),(0.01,0.99),(-3.0,5.0),(-math.log10(0.995),12.0)] if WIDE else [(0.07,1/3),(0.35,0.95),(math.log10(0.2),math.log10(2.1e4)),(-math.log10(0.95),12.0)]
stack=[box0]; done=0; maxub=-INF; nbox=0; t0=time.time(); fail=None
while stack:
    bx=stack.pop(); nbox+=1
    v=evaluate(*[I(lo,hi) for lo,hi in bx])
    if v is None: done+=1; continue
    if v.b<1: done+=1; maxub=max(maxub,v.b); continue
    w=[(hi-lo)/(b0[1]-b0[0]) for (lo,hi),b0 in zip(bx,box0)]
    if max(w)<1e-7: fail=bx; break
    k=w.index(max(w)); lo,hi=bx[k]; m=(lo+hi)/2
    b1=list(bx); b2=list(bx); b1[k]=(lo,m); b2[k]=(m,hi); stack+= [b1,b2]
    if nbox%200000==0: print('boxes',nbox,'stack',len(stack),'max certified ub %.4f'%maxub,'%.0fs'%(time.time()-t0),flush=True)
print('sigma*kappa max',SK,'| boxes',nbox,'| result:', 'CERTIFIED Phi<1 everywhere' if fail is None else 'FAILED at box %s'%fail,
      '| largest certified upper bound %.5f'%maxub,'| %.0fs'%(time.time()-t0))
