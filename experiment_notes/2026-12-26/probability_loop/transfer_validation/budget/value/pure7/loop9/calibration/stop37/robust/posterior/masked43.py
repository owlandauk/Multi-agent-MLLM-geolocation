"""Recompute coordinates from raw paid records and compare to cached replay."""
from final43 import *
import connect_bellman as conn
import json
import gzip

def verify(policy=candidate):
    root=conn.ref.ROOT.parent/'geo_research_dec26'
    with gzip.open(root/'replay.json.gz') as f:raw=json.load(f)
    with gzip.open(root/'hypotheses.gz') as f:aux=json.load(f)
    for ds in sets:
        tag=ds if ds in sets[:2] else 'yfcc26k'
        b,_=source(ds)
        a,o=controls42(ds,policy(ds))
        m=a['plan']
        rows=conn.chosen_rows(raw[tag]['rows'],aux[tag]['rows'],b.tie,m)
        x,records=conn.prepare(rows,b.tie)
        off=np.zeros_like(m,bool)
        lex=conn.access37(ds,x,visible(x,off,off)).places
        table,inputs=conn.terminal(x,records,lex)
        points=conn.points37(x,inputs,lex)
        old=points[x.i,table[0]]
        new=points[x.i,table[m,x.i]]
        change=evidence(x,m,old,new).mean(1)
        shift=geo(old,new)
        out=np.where((shift>25)&(shift<=2500)&(change<-.25),0,m)
        k=table[out,x.i]
        s=visible(x,m>=2,m%2==1)
        r=NS(x=np.where(s.ok[:,:,None],x.P,np.nan),i=x.i,s=s,
             lex=access37(ds,x,s).places,city=read39(ds,x,s)[0],p=points[x.i,k])
        assert np.isnan(r.city[~s.v]).all()
        assert np.isnan(r.x[~s.n,9:]).all()
        for wide in (False,True):
            pred=decide(r,wide)
            np.testing.assert_allclose(pred,coordinates(ds,m,wide),atol=1.e-7,rtol=0.)
            print(ds,wide,budget(m),hits(ds,pred).sum(0),flush=True)

if __name__=='__main__':verify()
