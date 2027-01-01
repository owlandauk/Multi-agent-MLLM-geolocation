"""Decompose a first-action gain and conditional continuation value."""
from net import *

def partial(c,h,alpha,mode):
    law,ix=h
    first={};later={};one=c.tables.one.copy()
    for a in (1,2):
        tab=law if a==1 else law.transpose(0,2,1,3)
        mass=tab[...,0].sum(2)
        pay=tab[...,1:].sum(2)/mass[:,:,None].clip(1.e-12)
        avg=tab[...,1:].sum((1,2))
        ratio=mass/(mass+.05)
        pay=avg[:,None]+(pay-avg[:,None])*ratio[:,:,None]
        now=pay[ix,:,a];then=pay[ix,:,3]-now
        if mode=='later':now=0.
        if mode=='now':then=0.
        if mode=='name':
            if a==2:now=0.
            else:then=0.
        if mode=='address':
            if a==1:now=0.
            else:then=0.
        first[a]=c.first[a]+alpha*now
        later[a]=c.tables.later[a]+alpha*then
        one[:,a-1]=lower(first[a],c.p[a],.1)-PRICES[a-1]
    return reprice(NS(**(vars(c)|dict(first=first,tables=NS(one=one,later=later)))),np.zeros(2))

def run_split(ds):
    b,pos=source(ds);m,old=freeze(ds);c=components(ds)
    base=hits(ds,old);table=scoring_table(ds)
    out={}
    for tag,opts in [('neutral',dict(importance=1)),('harm',dict(damage=2))]:
        h=forecast(ds,**opts)
        zero=partial(c,h,0.,'all')
        np.testing.assert_array_equal(replay(b,pos,zero,PRICES,CAP[ds],chunk=256)[0],m)
        for mode in ('now','later','name','address'):
            for a in (.025,.05):
                w=partial(c,h,a,mode)
                k,o=replay(b,pos,w,PRICES,CAP[ds],chunk=256)
                assert budget(k)==budget(m)
                out[tag,mode,a]=np.r_[(k!=m).sum(),(table[k,b.i]-base).sum(0)]
    print(ds,'done',flush=True)
    return out

if __name__=='__main__':
    data=[run_split(ds) for ds in sets]
    for k in data[0]:
        z=np.stack([r[k] for r in data])
        print(k,z[:,0],z[:,1:].sum(1),z[:,3],z[3,1:])
