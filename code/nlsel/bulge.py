"""Geometry of the response curve c(s) = (G(s), K(s)), K = H - G, on the computed non-linear stage games.
For each solved nl_*.json (code/gap_calib/out) and each prior p >= 0 (the solutions are odd in p), rebuild H, G with the
solver's own stage() (exec of nlmpbe.py up to its iteration), and compute on the interior type grid:
  ell_plus(t)  = G(t) - min{ g : (g,k) in conv c(I), k >= K(t) }   (up-left bulge at t)
  ell_minus(t) = max{ g : (g,k) in conv c(I), k <= K(t) } - G(t)   (down-right bulge at t)
Hypothesis (HB) of NLSEL.tex at a type b with Delta(b) >= 0 is ell_plus(b) = 0; its mirror at b with Delta(b) <= 0 is
ell_minus(b) = 0. We report where these vanish and the size of the bulges relative to the range of G.
Run: cd /tmp && python3 -I <path>/bulge.py <nl_file.json> [prior_stride]"""
import sys, os, json, numpy as np
sys.dont_write_bytecode=True
GC=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'gap_calib', '')
SRC=sys.argv[1]; STRIDE=int(sys.argv[2]) if len(sys.argv)>2 else 10
J=json.load(open(SRC)); P=J["params"]
sys.argv=['x',str(P['n1']),str(P['n2']),str(P['rho']),str(P['kappa']),str(P['sigma']),str(P['a']),str(P['q'])]
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    exec(open(GC+'nlmpbe.py').read().split('Pi=psi0*ps; Xf=chi0*ps')[0])
Pi=np.array(J['Pi']); Xf=np.array(J['X'])

def lower_hull(x,y):
    """lower convex hull (y as convex minorant of points sorted by x); returns function on x."""
    pts=sorted(zip(x,y)); h=[]
    for p in pts:
        while len(h)>=2 and (h[-1][0]-h[-2][0])*(p[1]-h[-2][1])-(h[-1][1]-h[-2][1])*(p[0]-h[-2][0])<=0: h.pop()
        h.append(p)
    hx,hy=np.array(h).T; return np.interp(x,hx,hy)
def upper_hull(x,y): return -lower_hull(x,-y)

inner=slice(3,NZ-3)
rows=[]
for i in range(NP//2,NP,STRIDE):
    p=ps[i]; Piu,Xu,kd,ok,bk,r,H,G=stage(p,Pi,Xf)
    z=zs[inner]; H=H[inner]; G=G[inner]; K=H-G; Delta=z+G-H; rr=r[inner]
    # psi = G as a function of K (K strictly increasing); convex minorant / concave majorant
    cm=lower_hull(K,G); CM=upper_hull(K,G)
    # min over k >= K(t) of the minorant: minorant of a nondecreasing function is nondecreasing, but take the suffix min to be safe
    suf=np.minimum.accumulate(cm[::-1])[::-1]; pre=np.maximum.accumulate(CM)
    ellp=G-suf; ellm=pre-G
    rangeG=G.max()-G.min(); tol=1e-9*max(1,abs(G).max())
    pos=Delta>=0; neg=Delta<=0
    # second differences of psi in K: sign of curvature
    d2=np.diff(G,2)/np.diff(K)[1:]**1  # rough
    k2=np.gradient(np.gradient(G,K),K)
    row=dict(p=float(p),kind=kd,m0=float(z[np.argmin(np.abs(Delta))]) if (Delta.min()<0<Delta.max()) else None,
      rangeG=float(rangeG),
      max_ellp_on_pos=float(ellp[pos].max()) if pos.any() else 0.0, share_pos_with_ellp0=float((ellp[pos]<=tol).mean()) if pos.any() else None,
      max_ellm_on_neg=float(ellm[neg].max()) if neg.any() else 0.0, share_neg_with_ellm0=float((ellm[neg]<=tol).mean()) if neg.any() else None,
      curv_min=float(k2[5:-5].min()), curv_max=float(k2[5:-5].max()),
      rate_range=float(rr.max()-rr.min()))
    rows.append(row)
    print(json.dumps(row))
out=dict(src=os.path.basename(SRC),params=P,rows=rows)
json.dump(out,open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'bulge_'+os.path.basename(SRC)),'w'),indent=1)
