"""Loader for the computed non-linear stage games of the gap (code/gap_calib/out/nl_*.json).
stage_at(J, i) returns the type grid z, H, G and the Theorem-N play r at prior index i, using the solver's own stage()
(exec of nlmpbe.py up to its iteration loop; the solver is not modified).  Also: hull geometry of c(s) = (G(s), K(s))."""
import sys, os, json, io, contextlib, numpy as np
GC=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'gap_calib', '')
class Game:
    def __init__(self, src):
        J=json.load(open(src)); P=J['params']; self.P=P; self.src=os.path.basename(src)
        argv=sys.argv; sys.argv=['x',str(P['n1']),str(P['n2']),str(P['rho']),str(P['kappa']),str(P['sigma']),str(P['a']),str(P['q'])]
        ns={}
        with contextlib.redirect_stdout(io.StringIO()):
            exec(open(GC+'nlmpbe.py').read().split('Pi=psi0*ps; Xf=chi0*ps')[0], ns)
        sys.argv=argv
        self.ns=ns; self.Pi=np.array(J['Pi']); self.X=np.array(J['X']); self.ps=ns['ps']; self.NP=ns['NP']; self.a=P['a']
    def stage_at(self, i, trim=3):
        Piu,Xu,kd,ok,bk,r,H,G=self.ns['stage'](self.ps[i],self.Pi,self.X)
        z=self.ns['zs']; sl=slice(trim,len(z)-trim)
        return dict(p=float(self.ps[i]),kind=kd,z=z[sl].copy(),H=H[sl].copy(),G=G[sl].copy(),r=r[sl].copy())

def lower_hull_fn(x,y):
    """convex minorant of the points (x_i,y_i), evaluated at the x_i (x sorted increasing)."""
    h=[]
    for p in zip(x,y):
        while len(h)>=2 and (h[-1][0]-h[-2][0])*(p[1]-h[-2][1])-(h[-1][1]-h[-2][1])*(p[0]-h[-2][0])<=0: h.pop()
        h.append(p)
    hx,hy=np.array(h).T; return np.interp(x,hx,hy)
def bulges(G,K):
    """ell_plus(t) = G(t) - min{g : (g,k) in conv c, k >= K(t)}, ell_minus(t) = max{g : k <= K(t)} - G(t)."""
    lo=lower_hull_fn(K,G); up=-lower_hull_fn(K,-G)
    ellp=G-np.minimum.accumulate(lo[::-1])[::-1]; ellm=np.maximum.accumulate(up)-G
    return np.maximum(ellp,0), np.maximum(ellm,0), lo, up
