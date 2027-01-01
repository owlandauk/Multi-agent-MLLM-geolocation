"""Exploratory paired checks. Inputs and prices frozen; labels only after choice."""
from route import *
from final43 import bootstrap,load
from candidate_stop37 import cost

def rank(ds,s,y,ratio=50,minimum=.05):
    pr=project(ds,y)
    f=freq(ds,s.q)
    # Switch away from a popular remote default only when two distinct prompt
    # families agree within 25 km and this alternative is much less recurrent.
    corroborated=sum(((s.d[:,:,sl]<=25)&(s.weights[:,None,sl]>0)).any(2).astype(int) for sl in s.fam)>=2
    rarity=np.log(f[:,:1]/f)
    allowed=s.valid&(s.gap>750)&corroborated&(rarity>np.log(ratio))
    value=(pr-pr[:,:1]).mean(2)+.02*rarity.clip(-5,5)
    k=np.where(allowed&(value>minimum),value,0).argmax(1)
    return s.q[s.r.i,k],k,pr[s.r.i,k]

def linear(sub):
    # Mean individual SL opinions for the active families, keeping base rates.
    n=sum((w>0).astype(float) for q,w in sub).clip(1)
    return NS(pro=sum(q*w/(1+w) for q,w in sub)/n,ignorance=sum((w>0)/(1+w) for q,w in sub)/n)

def compare(ds):
    b=source(ds)[0]
    m,old=freeze(ds)
    masks,_=controls42(ds,candidate(ds))
    np.testing.assert_array_equal(masks['plan'],m)
    assert all(budget(t)==budget(m) for t in masks.values())
    pred={};cal={}
    for key in ['plan','myopic','one_adv','simple','tight']:
        s=state(ds,masks[key]);sub=opinions(s)
        y=fuse(sub)
        pred[key],k,pr=rank(ds,s,y)
        if key=='plan':
            np.testing.assert_allclose(s.old,old,atol=1.e-8)
            print(ds,'N V',budget(m),'seconds',round(cost(m),2),'changes',(k>0).sum(),flush=True)
            cal['half']=project(ds,y,'half')[:,0]
            for name,v in [('full',y),('noSL',fuse(sub,False)),('noDST',linear(sub)),('noDiscount',fuse(opinions(s,False)))]:
                cal[name]=project(ds,v)[:,0]
                pred[name]=rank(ds,s,v)[0]
    pred['v43']=old
    # Evaluation only.
    h={k:hits(ds,q) for k,q in pred.items()}
    for tag,q in cal.items():
        brier,ece=metrics(q,h['v43'])
        print(tag,round(brier.mean(),5),round(ece.mean(),5),'200',round(brier[2],4),round(ece[2],4))
    refs=load(ds)[3]
    h.update(five=refs['five'],eight=refs['eight'])
    keys=['five','eight','v43','myopic','one_adv','simple','tight','noSL','noDST','noDiscount']
    draws=bootstrap(h,b.group,keys)
    w=(draws[:,:2]>0).all((1,2))
    old_w=(draws[:,:2]-draws[:,2:3]>0).all((1,2))
    print('joint',old_w.mean(),w.mean(),'hits',h['plan'].sum(0),'fix',(h['plan']>h['v43']).sum(0),'break',(h['plan']<h['v43']).sum(0))
    for j,k in enumerate(keys[2:],2):
        print(k,(h['plan']-h[k]).sum(0),'ci sum',np.round(np.percentile(draws[:,j].sum(1),[2.5,97.5]),1),flush=True)

if __name__=='__main__':
    assert sha(ARCHIVE.read_bytes())==LOCK
    for ds in sets:compare(ds)
