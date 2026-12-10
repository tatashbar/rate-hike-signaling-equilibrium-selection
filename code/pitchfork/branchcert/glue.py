"""Assemble the chains chain_s1..s4.jsonl (rho = 1/2) into one certified branch on f in [0.65, 0.70].
Checks: (1) consecutive q-intervals share endpoints exactly (rationals); (2) gluing inside a chain was checked in the run
(Kend_i in X_{i+1}); across chains it is checked here, Kend_last in X_first, or else the point Krawczyk image of
X_first at the shared q inside X_last (recomputed rigorously); (3) the certified pair boxes at f = 0.65 and 0.70
lie in the first and last boxes, so the branch passes through them; (4) every box misses Fix(R): |xt - R xt| > 2r."""
import sys,os,json,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); PIT=os.path.dirname(HERE); PRJ=os.path.join(PIT,'..','project')
sys.path.insert(0,os.path.join(PIT,'..','dgt1')); sys.path.insert(0,PRJ); sys.path.insert(0,os.path.join(PIT,'rho08')); sys.path.insert(0,PIT)
import brho
from brho import R,n,N
from r13_ia import IA,_up,_dn
from r13_disc import I
from r13_solve import qof
from r13_krawczyk import mr_mat
from fractions import Fraction as Fr
P=PIT+os.sep
tags=sys.argv[1].split(',') if len(sys.argv)>1 else ['s1','s2','s3','s4']
ch=[[json.loads(l) for l in open(os.path.join(HERE,'chain_%s.jsonl'%t))] for t in tags]
def inX(lo,hi,xt,r): return bool(np.all(np.asarray(lo)>=np.asarray(xt)-r) and np.all(np.asarray(hi)<=np.asarray(xt)+r))
rep=dict(chains={t:dict(boxes=len(c),f=[c[0]['f_lo'],c[-1]['f_hi']]) for t,c in zip(tags,ch)})
allb=[b for c in ch for b in c]
rep['n_boxes']=len(allb); rep['r_max']=max(b['r'] for b in allb); rep['r_min']=min(b['r'] for b in allb); rep['Z_max']=max(b['Z'] for b in allb)
rep['contiguous_q']=all(Fr(a['q_hi'])==Fr(b['q_lo']) for a,b in zip(allb[:-1],allb[1:]))
rep['f_cover']=[allb[0]['f_lo'],allb[-1]['f_hi']]
rep['q_ends_match_model']=[Fr(allb[0]['q_lo'])==qof(0.5,0.65), Fr(allb[-1]['q_hi'])==qof(0.5,0.70)]
rep['misses_FixR']=all(np.abs(np.array(b['xt'])-R(np.array(b['xt']))).max()>2*b['r'] for b in allb)
rep['min_asym_over_r']=min(np.abs(np.array(b['xt'])-R(np.array(b['xt']))).max()/b['r'] for b in allb)
glue=[]
for a,b in zip([c[-1] for c in ch[:-1]],[c[0] for c in ch[1:]]):
    ok1=inX(a['Kend_lo'],a['Kend_hi'],b['xt'],b['r']); ok2=None
    if not ok1:
        xt=np.array(b['xt']); r=b['r']; M,_,_,_=brho.solve(0.5,b['f_lo'],xt,it=0) if False else (brho.mk(0.5,b['f_lo'],xt),0,0,0)
        M.q=I(1); F1,J1,_=M.F(IA.c(xt),box=True); M.q=I(0); Fz,Jz,_=M.F(IA.c(xt),box=True)
        qs=I(Fr(b['q_lo'])); qf=float(Fr(b['q_hi'])+Fr(b['q_lo']))/2; A=np.linalg.inv(qf*J1.mid+(1-qf)*Jz.mid)
        Qb=I(Fr(b['q_lo'])); Qe=I(Fr(b['q_hi'])); M.q=IA(np.minimum(Qb.lo,Qe.lo),np.maximum(Qb.hi,Qe.hi))
        _,JX,_=M.F(IA(xt-r,xt+r),box=True); AJ=mr_mat(A,JX); B=np.maximum(np.abs(np.eye(N)-AJ.lo),np.abs(np.eye(N)-AJ.hi))
        Br=_up(B@np.full(N,r)*(1+(N+2)*2.3e-16)); AFs=mr_mat(A,qs*F1+(1.0-qs)*Fz)
        Ks=IA(_dn(xt-AFs.hi-Br),_up(xt-AFs.lo+Br)); ok2=inX(Ks.lo,Ks.hi,a['xt'],a['r'])
    glue.append(dict(at_f=b['f_lo'],Kend_in_next=ok1,Kstart_in_prev=ok2))
rep['cross_chain_glue']=glue
for fe,box,name in ((0.65,allb[0],'start'),(0.70,allb[-1],'end')):
    xa=np.load(P+'xasym_%.4f.npy'%fe); d=json.load(open(P+'asym_%.4f.json'%fe))
    # the certified pair is {x_a, R x_a}; the saved R x_a centre differs from R(x_a) by Newton round-off (< 1e-14)
    ins=dict(x_a=inX(xa-d['cert_xa']['r'],xa+d['cert_xa']['r'],box['xt'],box['r']),
             Rx_a=inX(R(xa)-d['cert_Rxa']['r']-1e-13,R(xa)+d['cert_Rxa']['r']+1e-13,box['xt'],box['r']))
    rep['certified_point_in_'+name]=dict(f=fe,member=[k for k,v in ins.items() if v],inside=any(ins.values()),Pi0_member=float(0.5*(xa[15]+xa[16])))
rep['Pi0_range']=[min(b['Pi0'] for b in allb),max(b['Pi0'] for b in allb)]
rep['all_ok']=bool(rep['contiguous_q'] and all(rep['q_ends_match_model']) and rep['misses_FixR'] and all(g['Kend_in_next'] or g['Kstart_in_prev'] for g in glue)
                   and rep['certified_point_in_start']['inside'] and rep['certified_point_in_end']['inside'] and abs(rep['f_cover'][1]-0.70)<1e-15 and rep['f_cover'][0]==0.65)
print(json.dumps(rep,indent=1)); json.dump(rep,open(os.path.join(HERE,'branch_cert_rho0.5_f0.65_0.70.json'),'w'),indent=1)
