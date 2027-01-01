import unittest
from stress42 import *
from option42 import adjusted, option
from final42 import candidate,outputs

class ConservativePlanner(unittest.TestCase):
    def test_reference(self):
        rng=np.random.default_rng(42)
        p=rng.dirichlet(np.ones(64),size=9).reshape(9,8,8,1)
        law=p*np.concatenate([np.ones_like(p),rng.random((9,8,8,4))],axis=-1)
        ref=backup(law,PRICES)
        same=robust(law,PRICES,eps=0,shared=0)
        for k in ('one','two'):
            np.testing.assert_allclose(getattr(ref,k),getattr(same,k),atol=1.e-12)
        for a in (1,2):
            np.testing.assert_allclose(ref.later[a],same.later[a],atol=1.e-12)
        for eps in [.1,(.25,.25)]:
            safe=robust(law,PRICES,eps=eps,shared=.5,shrink=.5)
            self.assertTrue(np.all(safe.two>=safe.one-1.e-12))
            self.assertTrue(np.all(safe.two<=ref.two+1.e-12))
            self.assertTrue(np.all(safe.one<=ref.one+1.e-12))

    def test_tail(self):
        p=np.array([[0,.1,.9]])
        x=np.array([[-10,-1,1.]])
        np.testing.assert_allclose(lower(x,p,.5),[-.1])
        np.testing.assert_allclose(lower(x,p,(.5,.25)),[.5])
        np.testing.assert_allclose(lower(x,p,(1,1)),[.8])

    def test_disjoint_candidate(self):
        ds='disjoint'
        paid,used,_=outputs(ds,candidate(ds))
        self.assertEqual(budget(paid['plan']),(314,780))
        self.assertEqual((paid['plan']!=used['plan']).sum(),7)
        y=score(ds,used)
        np.testing.assert_array_equal(y['plan'].sum(0),[105,353,573,909,1199])

    def test_paid_only(self):
        ds='disjoint'
        b,pos=source(ds)
        for c in [primary(ds),candidate(ds),option(adjusted(ds),PRICES)]:
            arms,o=allocate(ds,c)
            m=arms['plan']
            self.assertTrue(np.all(o[c.pilot]==2))
            self.assertTrue(np.all(m&o==o))
            x=NS(**{k:getattr(b,k).copy() for k in ('i','tie','a','D','text','spec','conf')})
            x.D[o!=1,9:,:]=np.nan
            x.D[o!=2,7,:]=np.nan
            x.conf[o!=2]=np.nan
            x.text[o!=2,7]=~x.text[o!=2,7]
            x.spec[o!=2,7]=~x.spec[o!=2,7]
            new,order=replay(x,None,c,PRICES,CAP[ds],chunk=256)
            np.testing.assert_array_equal(new,m)
            np.testing.assert_array_equal(order,o)

if __name__=='__main__':unittest.main()
