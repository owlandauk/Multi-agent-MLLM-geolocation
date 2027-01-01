"""One fixed-set Oracle and diagnostic checks. No evaluation data enter decisions."""
from confirm import *
import unittest

def check(ds,reps=4000):
    m,p=freeze(ds);s=state(ds,m)
    sub=opinions(s);y=fuse(sub);b=source(ds)[0]
    q,k,pr=rank(ds,s,y)
    assert np.isfinite(q).all() and (np.diff(pr,axis=1)>=0).all()
    # Pure corroboration + rarity control, independent of probability estimates.
    two=sum(((s.d[:,:,sl]<=25)&(s.weights[:,None,sl]>0)).any(2).astype(int) for sl in s.fam)>=2
    f=freq(ds,s.q)
    eligible=two&(s.gap>750)&s.valid&(f*50<f[:,:1])
    j=np.where(eligible,-f,-1).argmax(1)
    simple=s.q[b.i,j]
    # Missing evidence always receives the same cross-cohort base rate.
    scores={name:project(ds,v)[:,0] for name,v in
            [('plan',y),('noSL',fuse(sub,False)),('noDST',linear(sub))]}
    scores['half']=project(ds,y,'half')[:,0]
    # Scoring only, after evaluating the policies.
    truth=hits(ds,p);new=hits(ds,q)
    oracle=(geo(s.q,load(ds)[0].gt[:,None])[:,:,None]<=RADII).any(1)
    assert (oracle>=truth).all() and (oracle>=new).all()
    print(ds,'oracle',oracle.sum(0),np.round(100*oracle.mean(0),2),'gain/cap',
          np.round((new-truth).sum(0)/(oracle-truth).sum(0)*100,2),
          'no-score changes',np.sum(geo(simple,q)>.001),'net',(new-hits(ds,simple)).sum(0))
    loss={a:(v-truth)**2 for a,v in scores.items()}
    keys=['noSL','noDST','half']
    denom=np.zeros_like(truth,float)
    # Bootstrap normalized losses, accounting for variable photographer cluster sizes.
    vals=bootstrap({**loss,'minus_one':loss['plan']-1},b.group,keys+['minus_one'])
    means=(vals[:,:3].sum(2)/vals[:,3:].sum(2))
    print('Brier difference CI',np.percentile(means,[2.5,97.5],axis=0).round(4))
    if ds=='disjoint':
        r=load(ds)[3];d=bootstrap(dict(plan=new,five=r['five'],eight=r['eight'],old=truth),
             b.group,['five','eight','old'],reps=reps)
        print('joint',reps,(d[:,:2]>0).all((1,2)).mean(),(d[:,:2]>d[:,2:]).all((1,2)).mean())
    print('cal final',np.mean(metrics(pr,new),1).round(4),flush=True)

def poison():
    ds='disjoint';m,_=freeze(ds);b=source(ds)[0]
    def run():
        s=state(ds,m);return rank(ds,s,fuse(opinions(s)))
    ref=run()
    keys='P D text conf spec street H co gt med'.split()
    before={k:getattr(b,k) for k in keys}
    try:
        for key,x in before.items():setattr(b,key,x.copy())
        b.gt[:]=np.nan;b.med[:]=0
        b.street[m<2]=False;b.H[m<2]=0;b.conf[m<2]=0
        for row,col in [(m<2,7),(m%2==0,slice(9,None))]:
            b.P[row,col]=0.;b.D[row,col,:]=0.;b.D[row,:,col]=0.
            b.co[row,col]=0;b.spec[row,col]=True;b.text[row,col]=True
        for x,y in zip(run(),ref):np.testing.assert_array_equal(x,y)
    finally:
        for k,x in before.items():setattr(b,k,x)
    print('mask invariance OK',flush=True)

if __name__=='__main__':
    poison()
    for ds in sets:check(ds,40000)
