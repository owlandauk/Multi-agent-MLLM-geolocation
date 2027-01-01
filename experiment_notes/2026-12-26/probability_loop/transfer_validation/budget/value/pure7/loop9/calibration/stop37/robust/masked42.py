"""Recompute the exploratory candidate on raw, paid 7B replies."""
from final42 import *
import connect_bellman as conn
import json
import gzip

def verify():
    root=conn.ref.ROOT.parent/'geo_research_dec26'
    with gzip.open(root/'replay.json.gz') as f:raw=json.load(f)
    with gzip.open(root/'hypotheses.gz') as f:aux=json.load(f)
    for ds in sets:
        tag=ds if ds in sets[:2] else 'yfcc26k'
        b,_=source(ds)
        c=candidate(ds)
        a,u,o=outputs(ds,c)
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
        np.testing.assert_array_equal(out,u['plan'])
        k=table[out,x.i]
        truth,t,h,ref=load(ds)
        np.testing.assert_array_equal(k,t[out,x.i])
        hits=geo(points[x.i,k],truth.gt)[:,None]<=conn.RADII
        np.testing.assert_array_equal(hits,h[out,x.i])
        print(ds,len(m),'retained initial',sum(out!=m),'hits',hits.sum(0),flush=True)

if __name__=='__main__':verify()
