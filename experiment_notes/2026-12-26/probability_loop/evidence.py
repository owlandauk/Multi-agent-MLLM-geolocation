"""Prediction-only evidence and separate scoring, using frozen archives from offline_v4."""
from pathlib import Path
import sys, gzip, hashlib, json, os
import numpy as np
from collections import Counter
ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'offline_v4'
sys.path.insert(0,str(OLD))
from replay import B,G,V,X,C,N,Q,T,Split,summary,mask_top,gate,norm,sha,codehash,scale
TEMP=Path(os.environ.get('GEO_ARCHIVE','/private/tmp/geo_research_dec26'))
DEV='im2gps3k'
TEST=['yfcc4k','yfcc26k']
Q0=19
def load_file(f):
    with gzip.open(TEMP/f,'rt') as fin:return json.load(fin)

class Reader:
    def __init__(self):
        self.data=load_file('replay.json.gz')
        self.extra=load_file('extra_t0.gz')['fp16']
        self.aux=load_file('hypotheses.gz')
        lock=json.loads((OLD/'freeze.json').read_text())
        extra_ref=json.loads((OLD/'supplement.json').read_text())
        assert lock['code']==codehash()
        assert {k:v['hashes'] for k,v in self.data.items()}==lock['inputs']
        ids=set()
        for ds,src in self.data.items():
            r=self.aux[ds]
            assert src['hashes']['pipeline']==r['sha']
            assert {row['id'] for row in src['rows']}==r['rows'].keys()
            assert not ids.intersection(r['rows'])
            ids.update(r['rows'])
            if ds not in self.extra:continue
            extra=self.extra[ds]
            assert extra['sha']==extra_ref[ds]['sha_t0_fp16']
            for row in src['rows']:
                extra_row=extra['rows'][row['id']]
                assert max(abs(a-b) for a,b in zip(row['gt'],extra_row[:2]))<1e-6
                row['Q'].append(extra_row[2:])
    def split(self,ds):
        s=Split(self.data[ds],ds)
        aux=[self.aux[ds]['rows'][id] for id in s.ids]
        assert all(r[8]=='llm' and not r[9] for r in aux)
        s.post=np.array([[sum(val for name,val in a[0].items() if norm(name)==c)
                          if c else 0. for c in labels] for a,labels in zip(aux,s.cc)])
        s.steps=np.array([a[5:8] for a in aux],float)
        s.active=np.array([len([p for k,p in a[0].items() if norm(k) and p>0]) for a in aux])
        s.top=np.array([max([p for k,p in a[0].items() if norm(k)]+[0.]) for a in aux])
        return s

def const(s,j):return np.full(s.n,j,int)
def choose(s,j,options):
    return np.asarray(options)[j]
def take2(s,M,j,k):return M[s.i,j,k]
def mean_valid(a,valid,axis=-1):
    return (a*valid).sum(axis)/np.maximum(valid.sum(axis),1)

def init(s):
    # No absolute coordinate, ID, ground truth, or geographic priors enter these kernels.
    s.U=sum((s.D<=r).astype(np.float32) for r in T)/5
    s.soft=sum(1/(1+(s.D/r)**2) for r in T)/5
    s.soft*=s.D<1e5
    s.regional=sum(1/(1+(s.D/r)**2) for r in T[2:])/3
    s.regional*=s.D<1e5
    return s

def best(s,score,cols):
    return np.asarray(cols)[np.where(s.ok[:,cols],score[:,cols],-np.inf).argmax(1)]

def mbr(s,cols,kernel,action=None):
    k=getattr(s,kernel)
    return best(s,k[:,:,cols].sum(2),cols if action is None else action)

def base_set(s):
    out={'V3':s.base,'7B_direct':const(s,B),'32B_direct':const(s,X),'7B_hierarchy':const(s,V),
         '7B_geo':const(s,G),'7B_medoid6':s.A,'7B_gate':s.original(x=False),
         '7B_city':scale(s,x=False,rule='city',fine=500),
         'no_country':scale(s,rule='city',fine=500)}
    if s.hasQ:
        out.update(Q3_direct=const(s,Q0),Q3_medoid6=s.med([Q0]+Q),Q3_medoid5=s.med(Q),
                   mixed_gate=s.original(s.med(C+Q)),mixed_city=scale(s,s.med(C+Q),rule='city',fine=500),
                   mixed_noX=scale(s,s.med(C+Q),rule='city',fine=500,x=False))
    return out

def first(s):
    out=base_set(s)
    groups={'7B':C}
    if s.hasQ:groups.update(Q3=[Q0]+Q)
    for name,cols in groups.items():
        for kernel in ('U','soft','regional'):
            out[f'{name}_{kernel}']=mbr(s,cols,kernel)
    for name,extra in ([('same',[]),('mix',Q)] if s.hasQ else [('same',[])]):
        cols=C+extra
        for method in ('med','U','soft','regional'):
            a=s.med(cols) if method=='med' else mbr(s,cols,method)
            for x in (False,True):
                for rule in ('all','city','off'):
                    out[f'{name}_{method}_{int(x)}_{rule}']=scale(s,a,x=x,rule=rule,fine=500)
    return out

def recap(s,choices):
    return {k:summary(s,j) for k,j in choices.items()}

def dump(fname,obj):
    (ROOT/fname).write_text(json.dumps(obj,indent=1,allow_nan=False))

def show(res):
    for k,v in res.items():print(k,*v['net'],round(v['macro'],3))

if __name__=='__main__':
    s=init(Reader().split(DEV))
    r=recap(s,first(s))
    dump('round1_dev.json',r)
    show(r)
    print('sources',Counter(s.active),np.mean(s.steps,axis=0))
    for j in ('7B_gate','V3','mixed_city'):
        print(j,r[j]['acc'])

