import copy,unittest
from evaluate import *

class Check(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data,cls.cost=read(HERE/'pilot216/cache',True)
        cls.cases=[dataset(ds,data) for ds in ('im2gps3k','yfcc4k')]

    def test_mask(self):
        for (v,p,t),(w,y,_) in (self.cases,self.cases[::-1]):
            bank=memory(w,y,v)
            limit=COST[v.mask].sum()
            plan=run(v,p,bank,self.cost,limit)
            paid=plan.a|plan.b
            self.assertTrue((~((paid&Z)>0)|((paid&P)>0)).all())
            self.assertLessEqual(plan.spend,limit)
            fake=copy.deepcopy(p)
            fake.cue[(paid&P)==0]=99
            fake.full[(paid&F)==0]=np.nan
            fake.guided[(paid&Z)==0]=np.nan
            fake.random[:]=np.nan
            for m in [1,2,3]:
                fake.branches[(paid&m)!=m,m]=np.nan
            x=copy.deepcopy(v)
            x.first[:]=99;x.mask[:]=99
            r=run(x,fake,bank,self.cost,limit)
            for k in ('a','b','pos','score','first_q','selected'):
                np.testing.assert_array_equal(getattr(plan,k),getattr(r,k))
            for arm in [precommit(v,p,bank,self.cost,plan),matched(v,p,plan,self.cost,'conflict')]:
                self.assertAlmostEqual(plan.spend,arm.spend)
            self.assertEqual(run(v,p,bank,self.cost,0.).spend,0)
    def test_contingent(self):
        # A screen with no immediate utility can be worthwhile if only
        # one of two replies warrants zooming.
        h={a:np.zeros((1,5,1+len(following(a)))) for a in ACTIONS}
        for z in h.values():z[0,:2,0]=.5
        h[P][0,0,-1]=.5*.8
        h[P][0,1,-1]=-.5*.8
        c={k:float(k!=0) for k in NAMES}
        q,_,br=bellman(h,c,.1)
        self.assertAlmostEqual(q[0,-1],.25)
        self.assertEqual(br[P].actions[br[P].choice[0,0]],Z)
        self.assertEqual(br[P].choice[0,1],0)
        self.assertLess(bellman(h,c,.1,1)[0][0,-1],0)
    def test_yager_and_repeat(self):
        pool=np.full((1,10,2),np.nan)
        pool[0,0:2]=[0.,0.]
        pool[0,7]=[40.,40.]
        q,k=support(pool,sl=False)
        self.assertTrue(np.all(k[0,0]==1))
        self.assertTrue(np.all(q[0,0]==.5))
        q0=support(pool)[0]
        pool[0,2:7]=[0.,0.]
        np.testing.assert_allclose(support(pool)[0][0,0],q0[0,0])
    def test_overlap_exclusion(self):
        (v,p,_),(w,y,_)=self.cases
        fake=copy.deepcopy(w)
        fake.group[0]=v.group[0]
        fake.ids[1]=v.ids[0]
        self.assertLessEqual(memory(fake,y,v).n,len(w.i)-2)
if __name__=='__main__':unittest.main()
