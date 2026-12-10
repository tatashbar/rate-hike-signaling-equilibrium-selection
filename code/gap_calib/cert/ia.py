# Copied unchanged from split/code/project/r13_ia.py (the companion's interval arithmetic and interval duals).
# Round 13: minimal interval arithmetic on numpy arrays with outward rounding (np.nextafter),
# and forward-mode duals whose value and gradient are intervals. Used for the Krawczyk test.
import numpy as np
INF=np.inf
def _dn(x): return np.nextafter(x,-INF)
def _up(x): return np.nextafter(x, INF)
class IA:
    __slots__=('lo','hi')
    def __init__(s,lo,hi=None,exact=False):
        lo=np.asarray(lo,dtype=float); hi=lo if hi is None else np.asarray(hi,dtype=float)
        s.lo,s.hi=lo,hi
    @staticmethod
    def c(x): return x if isinstance(x,IA) else IA(x,x)
    @property
    def mid(s): return 0.5*(s.lo+s.hi)
    @property
    def rad(s): return _up(0.5*(s.hi-s.lo))
    def __add__(s,o):
        if isinstance(o,Dual): return NotImplemented
        o=IA.c(o); return IA(_dn(s.lo+o.lo),_up(s.hi+o.hi))
    __radd__=__add__
    def __neg__(s): return IA(-s.hi,-s.lo)
    def __sub__(s,o):
        if isinstance(o,Dual): return NotImplemented
        o=IA.c(o); return IA(_dn(s.lo-o.hi),_up(s.hi-o.lo))
    def __rsub__(s,o): return IA.c(o)-s
    def __mul__(s,o):
        if isinstance(o,Dual): return NotImplemented
        o=IA.c(o); p=np.stack(np.broadcast_arrays(s.lo*o.lo,s.lo*o.hi,s.hi*o.lo,s.hi*o.hi))
        return IA(_dn(p.min(0)),_up(p.max(0)))
    __rmul__=__mul__
    def inv(s):
        if np.any((s.lo<=0)&(s.hi>=0)): raise ZeroDivisionError('interval contains 0')
        return IA(_dn(1/s.hi),_up(1/s.lo))
    def __truediv__(s,o):
        if isinstance(o,Dual): return NotImplemented
        return s*IA.c(o).inv()
    def __rtruediv__(s,o): return IA.c(o)*s.inv()
    def sqrt(s):
        if np.any(s.lo<0): raise ValueError('sqrt of negative')
        return IA(_dn(np.sqrt(s.lo)),_up(np.sqrt(s.hi)))
    def __getitem__(s,i): return IA(s.lo[i],s.hi[i])
    def sum(s,axis):
        # float sums plus a rigorous bound n*eps*sum|x| on the summation error (plus a tiny underflow guard)
        n=s.lo.shape[axis]; m=np.maximum(np.abs(s.lo),np.abs(s.hi)).sum(axis)
        e=_up(_up((n+1)*np.finfo(float).eps*m)+1e-300)
        return IA(_dn(s.lo.sum(axis)-e),_up(s.hi.sum(axis)+e))
    def hull(s,o): o=IA.c(o); return IA(np.minimum(s.lo,o.lo),np.maximum(s.hi,o.hi))
    def contains(s,x): return np.all((s.lo<=x)&(x<=s.hi))
    @property
    def shape(s): return s.lo.shape
def where(c,a,b):
    a=IA.c(a); b=IA.c(b); return IA(np.where(c,a.lo,b.lo),np.where(c,a.hi,b.hi))
def stack(lst,axis=0): return IA(np.stack([IA.c(x).lo for x in lst],axis),np.stack([IA.c(x).hi for x in lst],axis))
class Dual:
    """value v: IA shape S; gradient g: IA shape S+(n,)"""
    __slots__=('v','g')
    def __init__(s,v,g): s.v,s.g=v,g
    @staticmethod
    def const(x,n):
        x=IA.c(x); z=np.zeros(x.shape+(n,)); return Dual(x,IA(z,z))
    def __add__(s,o):
        if isinstance(o,Dual): return Dual(s.v+o.v,s.g+o.g)
        return Dual(s.v+o,s.g)
    __radd__=__add__
    def __neg__(s): return Dual(-s.v,-s.g)
    def __sub__(s,o):
        if isinstance(o,Dual): return Dual(s.v-o.v,s.g-o.g)
        return Dual(s.v-o,s.g)
    def __rsub__(s,o): return (-s)+o
    def __mul__(s,o):
        if isinstance(o,Dual): return Dual(s.v*o.v, s.g*ex(o.v)+ex(s.v)*o.g)
        o=IA.c(o); return Dual(s.v*o, s.g*ex(o))
    __rmul__=__mul__
    def inv(s): iv=s.v.inv(); return Dual(iv, -(s.g*ex(iv*iv)))
    def __truediv__(s,o):
        if isinstance(o,Dual): return s*o.inv()
        return s*IA.c(o).inv()
    def __rtruediv__(s,o): return s.inv()*o
    def sqrt(s): r=s.v.sqrt(); return Dual(r, s.g*ex(IA.c(0.5)/r))
    def __getitem__(s,i): return Dual(s.v[i],s.g[i])
    def sum(s,axis): return Dual(s.v.sum(axis),s.g.sum(axis))   # axis must be >=0 and not the gradient axis
def ex(x):
    x=IA.c(x); return IA(x.lo[...,None],x.hi[...,None])
