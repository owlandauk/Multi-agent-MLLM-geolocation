"""Recompute the image-level coordinate on masked 7B input after routing."""
from pathlib import Path
import sys
import gzip
import json
import numpy as np
from allocations import schedule, hybrid_world, sets, source, combined, run
from v37_data import ref, access37, visible, points37, country, EMPTY, geo, RADII, load
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'live37'))
from online37 import prepare, terminal


def chosen_rows(data, aux, ties, m):
    bytie={x['tie']:x for x in data}
    rows=[]
    for tie,mask in zip(ties,m):
        x=bytie[tie]
        row=dict(B=x['B'], C=x['C'], G=x['G'], V=EMPTY, N=[EMPTY]*5, mass={}, conf=[0]*6)
        if mask&1:
            row['N']=x['N']
        if mask&2:
            row['V']=x['V']
            z=aux[x['id']]
            row['mass']={country([None,None,c]):v for c,v in z[0].items() if country([None,None,c])}
            row['conf']=[max(z[0].values(),default=0),max([p[1] for p in (z[1] or [])],default=0),
                         max([p[1] for p in (z[2] or [])],default=0),*z[5:8]]
        rows.append(row)
    return rows


def predict(ds,rows,tie,m):
    b,records=prepare(rows,tie)
    off=np.zeros_like(m,bool)
    visible0=visible(b,off,off)
    lex=access37(ds,b,visible0).places
    assert np.isnan(lex[:,7:]).all()
    table,inputs=terminal(b,records,lex)
    k=table[m,b.i]
    assert not np.any((k==8)|((k==7)&(m<2))|((k>=9)&(k<14)&(m%2==0)))
    return k,points37(b,inputs,lex)[b.i,k]


def allocation(ds,adaptive=True):
    w=hybrid_world(ds)
    if not adaptive:
        return schedule(ds,w)[0]['plan']
    b=source(ds)[0]
    price=.014
    prices=np.array([4.412/14.1054,1.])*price
    c=combined(ds,w,prices,.5,.5,.5)
    arms,_=run(ds,c,b.vlim/len(b.i),price,True,chunk=256)
    return arms['plan']


def verify(datasets,adaptive=True):
    base=ref.ROOT.parent/'geo_research_dec26'
    with gzip.open(base/'replay.json.gz') as f:raw=json.load(f)
    with gzip.open(base/'hypotheses.gz') as f:aux=json.load(f)
    for ds in datasets:
        tag=ds if ds in sets[:2] else 'yfcc26k'
        b,_=source(ds)
        m=allocation(ds,adaptive)
        rows=chosen_rows(raw[tag]['rows'],aux[tag]['rows'],b.tie,m)
        k,pos=predict(ds,rows,b.tie,m)
        # Truth and frozen score comparison only after the actual predictions are made.
        b,t,h,_=load(ds)
        hits=geo(pos,b.gt)[:,None]<=RADII
        print(ds,len(m),'changed terminal indices',sum(k!=t[m,b.i]),'hits',hits.sum(0),flush=True)
        np.testing.assert_array_equal(k,t[m,b.i])
        np.testing.assert_array_equal(hits,h[m,b.i])


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--fixed', action='store_true', help='use a fixed 40% hierarchy quota')
    parser.add_argument('datasets', nargs='*')
    args=parser.parse_args()
    verify(args.datasets or sets,adaptive=not args.fixed)
