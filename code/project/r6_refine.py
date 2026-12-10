# Grid refinement (error estimate) and probe beyond q*.
import sys, json; sys.path.insert(0,'.')
from multiprocessing import Pool
from r6_gap import run
if __name__=='__main__':
    cases=[(0.5,1.0,0.7,61,401),(0.5,1.0,0.95,61,401),(0.7,1.0,0.7,61,401),(0.9,4.0,0.7,61,401),
           (0.5,1.0,0.99,31,201),(0.5,1.0,1.05,31,201),(0.5,1.0,1.2,31,201),(0.5,1.0,1.5,31,201)]
    with Pool(4) as p: res=p.map(run,cases)
    json.dump(res,open('r6_refine_results.json','w'))
