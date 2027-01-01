"""Explore stratified, value-aware pilot purchases using only the initial view."""
from route43 import *
from robust42 import values,augment,robust,priors,controls,PRICES

def pilot43(ds,seed=None,mode='local',fraction=.75):
    b=source(ds)[0]
    f=controls(ds)
    first={'local':f.local,'simple':f.simple,'dense':f.loc,'spread':f.n0}[mode]
    # Spend more pilot queries on images likely to benefit from the hierarchy.
    top=buy(b,first,len(b.i)//2)
    order=np.zeros(len(b.i)) if seed is None else np.random.default_rng(seed).random(len(b.i))
    count=round(.05*len(b.i));k=round(count*fraction)
    pilot=buy(b,order+2*top,k)|buy(b,order+2*~top,count-k)
    assert pilot.sum()==count
    # Inverse sampling fraction for each of the two strata, with a Beta(1,1) prior.
    good=sum((b.spec[pilot&stratum,7].mean()*stratum.mean()) for stratum in (top,~top))
    rate=(1+count*good)/(2+count)
    p=priors(ds)[1]
    strength=max(2*rate-1,0)**2
    region=strength*(f.p[:,3:].sum(1)+.25)*f.n0.clip(0,1)
    before=f.local+.25*region
    after=f.local[:,None]*[.25,.25,.5,.75,.75,.75,1]+region[:,None]*[0,.25,.5,.5,.75,1,1.5]
    after=before[:,None]+(after-before[:,None])*(1-f.near+.1)[:,None]
    before=.5*(before+(p*after).sum(1))-.15*f.tight
    after=np.column_stack([after-.15*f.tight[:,None],before])
    w=world42(ds)
    chunks=[]
    for j in range(0,len(b.i),1024):
        ids=b.i[j:j+1024]
        table=augment(w.law[w.index[ids]],f,before,after,ids,.5,.5,.5)
        chunks.append(robust(table,PRICES,.1,.5,.5))
    def merge(k):return {a:np.vstack([getattr(g,k)[a] for g in chunks]) for a in (1,2)}
    s=NS(one=np.vstack([g.one for g in chunks]),later=merge('later'))
    c=NS(tables=s,index=b.i,events='reply',pilot=pilot,first=merge('first'),
         p={a:w.law[...,0].sum(3-a)[w.index] for a in (1,2)})
    return reprice(adjust43(ds,c),np.zeros(2))

if __name__=='__main__':
    ds='disjoint'
    for mode in ['local','simple','dense','spread']:
        for frac in [.75,.9]:
            print(mode,frac,end=' ')
            stress(ds,lambda ds,s:pilot43(ds,s,mode,frac))
