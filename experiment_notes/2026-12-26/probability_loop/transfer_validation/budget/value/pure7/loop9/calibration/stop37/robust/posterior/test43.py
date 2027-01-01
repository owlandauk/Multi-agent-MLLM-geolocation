"""Geometry, masked access, matched budgets and repeatability for V43."""
import unittest
from final43 import *
from stability43 import scoring_table

class SpatialTests(unittest.TestCase):
    def test_sphere(self):
        x=np.array([[0.,178.5],[88.5,0.]])
        y=np.array([[0.,-178.5],[88.5,180.]])
        q=toward(x,y,np.full(2,.5))
        self.assertTrue(np.all(geo(x,y)>200))
        self.assertTrue(np.all(geo(q,x)<=200))
        np.testing.assert_allclose(geo(q,x),geo(q,y),atol=1.e-7)

    def test_cache(self):
        ds='disjoint'
        b,_=source(ds)
        for policy in [candidate,pilot43]:
            c=policy(ds)
            a,o=controls42(ds,c)
            for k,m in a.items():
                self.assertEqual(budget(m),CAP[ds])
                self.assertTrue(np.all((m>=0)&(m<=3)))
                pred=coordinates(ds,m)
                self.assertTrue(np.isfinite(pred).all())
                np.testing.assert_array_equal(hits(ds,pred),scoring_table(ds)[m,b.i])

    def test_poison_unpaid(self):
        ds='disjoint'
        b,_=source(ds)
        m=controls42(ds,candidate(ds))[0]['plan']
        reference=coordinates(ds,m)
        fields=['P','D','text','conf','spec','street','H','co','gt','med']
        prior={k:getattr(b,k) for k in fields}
        try:
            for k,x in prior.items():setattr(b,k,x.copy())
            b.gt[:]=np.nan
            b.med[:]=0
            b.street[m<2]=False
            b.H[m<2]=0
            b.conf[m<2]=0
            for sel,j in [(m<2,7),(m%2==0,slice(9,None))]:
                b.P[sel,j]=0.
                b.co[sel,j]=0
                b.D[sel,j,:]=0.
                b.D[sel,:,j]=0.
                b.spec[sel,j]=True
                b.text[sel,j]=True
            np.testing.assert_array_equal(coordinates(ds,m),reference)
        finally:
            for k,x in prior.items():setattr(b,k,x)

if __name__=='__main__':unittest.main()
