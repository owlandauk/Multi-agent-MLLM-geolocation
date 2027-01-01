"""Integration checks with frozen development records, without holdout data."""
import unittest
from types import SimpleNamespace as NS
import numpy as np
from blend_bellman import (hybrid_world, combined, augment, run, budget, controls,
                           replay, source, values, priors, sets, initial, utility)
from batch_bellman import check


class Integration(unittest.TestCase):
    def test_adaptive_branching(self):
        for ds in sets:
            b,pos=source(ds)
            w=hybrid_world(ds)
            prices=.014*np.array([4.412/14.1054,1.])
            c=combined(ds,w,prices,.5,.5,.5)
            a,o=run(ds,c,b.vlim/len(b.i),.014,True,chunk=256)
            m=a['plan']
            self.assertTrue(budget(m)[1]<b.vlim)
            self.assertTrue(np.all(m[c.pilot]>=2))
            self.assertTrue(np.all((m&o)==o))
            self.assertTrue(all(budget(v)==budget(m) for v in a.values()))
            # Changing second answers cannot influence first or second purchases.
            x=NS(**{k:getattr(b,k).copy() for k in ('i','tie','a','D','text','spec','conf')})
            x.D[o!=1,9:,:]=np.nan
            x.D[o!=2,7,:]=np.nan
            x.conf[o!=2]=np.nan
            x.text[o!=2,7]=~x.text[o!=2,7]
            x.spec[o!=2,7]=~x.spec[o!=2,7]
            new,order=replay(x,None,c,prices,(b.nlim,b.vlim),allow_stop=True,chunk=256)
            np.testing.assert_array_equal(new,m)
            np.testing.assert_array_equal(order,o)

    def test_backup_and_masking(self):
        for ds in sets:
            with self.subTest(dataset=ds):
                b,pos=source(ds)
                w=hybrid_world(ds)
                prices=.007*np.array([4.412/14.1054,1.])
                c=combined(ds,w,prices,.5,.5,.5)
                f=controls(ds)
                before,after=values(b,f,priors(ds)[1],c.pilot)
                ids=np.linspace(0,len(b.i)-1,12,dtype=int)
                table=augment(w.law[w.index[ids]],f,before,np.column_stack([after,before]),ids,.5,.5,.5)
                check(table,prices)
                a,o=run(ds,c,chunk=256,adaptive=True)
                m=a['plan']
                cap=(int(b.nlim),round(.4*len(b.i)))
                self.assertEqual(budget(m),cap)
                self.assertTrue(all(budget(v)==cap for v in a.values()))
                # Reveal first answers only. Even the second paid answer cannot
                # affect which items get two calls. Strip all comparison fields.
                x=NS(**{k:getattr(b,k).copy() for k in ('i','tie','a','D','text','spec','conf','co')})
                x.D[o!=1,9:,:]=np.nan
                x.D[o!=1,:,9:]=np.nan
                x.D[o!=2,7,:]=np.nan
                x.D[o!=2,:,7]=np.nan
                x.conf[o!=2]=np.nan
                x.text[o!=2,7]=~x.text[o!=2,7]
                x.spec[o!=2,7]=~x.spec[o!=2,7]
                g=utility(initial(x),priors(ds)[0])
                for name in ('n0','local','simple'):
                    np.testing.assert_array_equal(getattr(g,name),getattr(f,name))
                for u,v in zip(values(x,g,priors(ds)[1],c.pilot),(before,after)):
                    np.testing.assert_array_equal(u,v)
                out,seq=replay(x,None,c,prices,cap,allow_stop=True,chunk=256)
                np.testing.assert_array_equal(out,m)
                np.testing.assert_array_equal(seq,o)


if __name__=='__main__':
    unittest.main()
