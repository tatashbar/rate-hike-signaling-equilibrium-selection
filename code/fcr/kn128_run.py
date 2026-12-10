# Run code/r17_kn160.py at 128/160 from this scratch folder (outputs land here; project code is read-only).
import sys,runpy,os
_R=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C=os.path.join(_R,'project')
sys.path.insert(0,C)
sys.argv=['r17_kn160.py','128','160',os.path.join(_R,'bound_assist2','x_128_160.npy'),'1e-10']
runpy.run_path(C+'/r17_kn160.py',run_name='__main__')
