# Gap range [q_M,q*): sign of h>=1 forecast revisions from the computed and certified equilibria.
# Revisions per unit of the signal, via Lemma U: d/dm E[F(rho(p+e))|y] in [rho/2 inf F', rho/2 sup F'], iterated rho^h.
import json,os,numpy as np
P=os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),'project')+'/'
g=json.load(open(P+'r6_gap_results.json'))
print('r6 (uncertified, 36 cases): rho a frac  minPi\' maxPi\'  minX\' maxX\'')
mPi=mX=9
for d in g:
    pg=np.array(d['pg']); sP=np.diff(d['Pi'])/np.diff(pg); sX=np.diff(d['X'])/np.diff(pg)
    mPi=min(mPi,sP.min()); mX=min(mX,sX.min())
    print(d['rho'],d['a'],d['frac'],'%.4g %.4g %.4g %.4g'%(sP.min(),sP.max(),sX.min(),sX.max()))
print('overall min Pi slope %.4g, min X slope %.4g'%(mPi,mX))
print('\ncertified (Krawczyk, a=1, sigma=1): X slope >= z_min - slope_hi; h=1 revision bounds (rho/2)[inf,sup]')
out=[]
for r in ('0.5','0.7','0.9'):
    B=json.load(open(P+'r13_batch_%s.json'%r)); Q=json.load(open(P+'r13_post_%s.json'%r))
    for b,q in zip(B,Q):
        assert b['ok'] and b['f']==q['f']
        rho=b['rho']; Xlo=q['z_min']-b['slope_hi']
        row=dict(rho=rho,f=b['f'],Pi_lo=b['slope_lo'],Pi_hi=b['slope_hi'],X_lo=Xlo,
                 dEpi1=[rho/2*b['slope_lo'],rho/2*b['slope_hi']],dEx1_lo=rho/2*Xlo)
        out.append(row); print('rho=%.1f f=%.2f  Pi\' in [%.5f,%.5f]  X\' >= %.5f  dE pi_{t+1} in [%.5f,%.5f]  dE x_{t+1} >= %.5f'%(rho,b['f'],b['slope_lo'],b['slope_hi'],Xlo,*row['dEpi1'],row['dEx1_lo']))
json.dump(out,open('gap_certified.json','w'),indent=1)
print('all certified X lower bounds positive:',all(o['X_lo']>0 for o in out))
