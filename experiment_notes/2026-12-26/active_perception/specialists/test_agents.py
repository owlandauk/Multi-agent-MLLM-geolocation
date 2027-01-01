import copy,unittest
from policy import *
from worker_agents import alternatives,prompt

class Checks(unittest.TestCase):
    def test_decoding(self):
        for d,r in sample():
            self.assertEqual(decode('challenge',r,'A | fact'),alternatives(r)[0])
            self.assertIsNone(decode('challenge',r,'C | fact'))
            if len(r['hyps'])==1:self.assertIsNone(decode('challenge',r,'B | fact'))
            for a in AGENTS:
                self.assertIsNone(decode(a,r,'NONE'))
                self.assertNotIn(r['name'],prompt(a,r))
                if a!='challenge':self.assertEqual(prompt(a,r),prompt(a,{}))
        self.assertIsNone(decode('sign',{},'90.1, 0 | abc'))
        self.assertIsNone(decode('road',{},'50, 0 | NONE'))
        self.assertEqual(decode('terrain',{},'50, -2 | cape'),(50.,-2.))

    def test_hidden_answers(self):
        sets,cost=inputs(False)
        (v,p,_),(w,h,_)=sets.values()
        v.defaults=w.defaults=guard_memory(w,h,v)
        for a in AGENTS:
            # Exercise new code paths with mock data only. No synthetic results saved.
            cost[a]=1.
            for x,y in ((v,p),(w,h)):
                y.views[a]=x.initial[:,1:2].copy()
        bank=forecast(w,h,v,ALL)
        self.assertEqual(route(v,p,bank,cost,0.).spend,0.)
        cap=2*len(v.i)
        plan=route(v,p,bank,cost,cap)
        self.assertLessEqual(plan.spend,cap)
        fake=copy.deepcopy(p)
        for i,path in enumerate(plan.paths):
            if 'zoom' in path:self.assertEqual(path[0],'plan')
            if 'plan' not in path:fake.cue[i]=999
            for a in fake.views:
                if a not in path:fake.views[a][i]=[10.,-50.]
        other=route(v,fake,bank,cost,cap)
        self.assertEqual(other.paths,plan.paths)
        np.testing.assert_array_equal(other.pos,plan.pos)
        np.testing.assert_array_equal(other.scores,plan.scores)
        with self.assertRaises(AssertionError):fuse(v,p,v.i,('full','zoom'))

    def test_abstain(self):
        sets,cost=inputs(False)
        v,p,_=sets['im2gps3k']
        p.views['sign']=np.full((len(v.i),1,2),np.nan)
        np.testing.assert_array_equal(fuse(v,p,v.i,('sign','stop')).pos,v.base)
        self.assertTrue((symbol(v,p,v.i,'sign')==4).all())
        self.assertFalse(guard_memory(v,p,v).size)
if __name__=='__main__':unittest.main()
