from bench import *
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from evidence import Reader,Q,Q0
def control():
    reader=Reader()
    for ds in DS[:2]:
        b=read(ds)
        s=reader.split(ds)
        assert np.array_equal(b.tie,s.tie) and np.array_equal(b.ref,s.h0)
        q=s.H[:,Q0].astype(int)
        med=s.hit(s.med(Q)).astype(int)
        print(ds,len(q),s.ok[:,Q0].sum(),q.sum(0),100*q.mean(0),'med',100*med.mean(0),'prev delta',(b.orig-q).sum(0))
        np.savez('/private/tmp/geo_pomdp_budget/'+ds+'_q3.npz',direct=q,med=med,coords=s.P[:,Q+[Q0]],tie=b.tie)
if __name__=='__main__':control()
