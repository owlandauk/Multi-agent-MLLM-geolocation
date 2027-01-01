import unittest,copy
from memory43 import *
from cache43 import dataset,point,HERE
from worker import box
from PIL import Image
class Replay(unittest.TestCase):
    def test_cells(self):
        im=Image.new('RGB',(681,1024))
        for j in range(1,10):
            x,y,a,b=box(im,j)
            self.assertTrue(0<=x<a<=681 and 0<=y<b<=1024)
            self.assertEqual((a-x,b-y),(340,512))
    def test_parser(self):
        self.assertEqual(point('52.1, -0.5 | road 32'),(52.1,-.5))
        self.assertTrue(np.isnan(point('not known')).all())
    def test_schedule(self):
        # Synthetic replies for invariants, never used for empirical estimates.
        jobs=[]
        for ds in ['im2gps3k','yfcc4k']:
            z=np.load(HERE/(ds+'.npz'))
            replies={k:dict(cue=j%5,guided=x[0],random=x[1],full=x[2]) for j,(k,x) in enumerate(zip(z['ids'],z['initial']))}
            jobs.append(dataset(ds,replies))
        for (v,p,t),(w,f,_) in [jobs,jobs[::-1]]:
            memory=learn(w,f,v)
            h=law(memory,initial(v,p))
            for price in [0,.001,.1]:backup(h,price,1,1)
            costs=dict(plan=1.,guided=1.2,random=1.3,full=1.5)
            a=schedule(v,p,costs,memory)
            for k,values in a.items():
                self.assertLessEqual(values.cost,BASE+COST[v.mask].mean())
                hidden=copy.deepcopy(p)
                hidden.cue[~values.screen]=4
                hidden.full[~values.full]=np.nan
                hidden.guided[~(values.read&~values.full)]=np.nan
                hidden.random[:]=np.nan
                for m in range(4):
                    hidden.branches[(values.m!=m)&(v.first!=m),m]=np.nan
                other=schedule(v,hidden,costs,memory)[k]
                np.testing.assert_array_equal(other.read,values.read)
                np.testing.assert_allclose(other.pos,values.pos)
if __name__=='__main__':unittest.main()
