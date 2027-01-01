"""Pairwise opinions about correction versus damage, restricted to paid coordinates."""
from net import *
from v37_data import geoinfo

def context45(ds,s):
    r=s.r
    name=geoinfo(ds)
    np.testing.assert_array_equal(name.tie,source(ds)[0].tie)
    # A name and its deterministic geocode share one observation.
    words=np.where(r.s.ok,name.named,'')
    words=np.concatenate([words[:,:6],words[:,:6],words[:,6:7],words[:,9:14],
                          words[:,7:8],np.where(r.s.v[:,None],name.keys[:,1:3],'')],1)
    f=freq(ds,s.q)
    ratio=np.log(f[:,:1]/f)
    flags=np.stack([((s.d[:,:,sl]<=25)&(s.weights[:,None,sl]>0)).any(2) for sl in s.fam],2)
    region=np.stack([((s.d[:,:,sl]<=200)&(s.weights[:,None,sl]>0)).any(2) for sl in s.fam],2)
    return NS(words=words,f=f,log=ratio,flags=flags,region=region)

def relation(ds,s,x,corr=True):
    # Same textual answer or near-identical coordinates in multiple families
    # are correlated. Never make a duplicate vote as strong as a new witness.
    ok=np.isfinite(s.x).all(2)
    d=geo(s.x[:,:,None],s.x[:,None])
    alias=(x.words[:,:,None]==x.words[:,None])&(x.words[:,:,None]!='')
    common=((d<1)|(alias&(d<=200)))&ok[:,None]&ok[:,:,None]
    mult=sum(common[:,:,sl].any(2).astype(float) for sl in s.fam).clip(1)
    weight=s.weights/(mult if corr else 1.)
    # Reliability discount for mass concentrated on a common city or duplicate.
    target=freq(ds,s.x)
    repeated=(d<=25).sum(2)
    if corr:weight/=np.sqrt(1+np.minimum(target/.005,4.)*(repeated>1))
    trials=[]
    for sl in s.fam:
        w=weight[:,sl]
        total=w.sum(1)[:,None,None]
        # Compare only evidence which distinguishes the two locations.
        gains=[];harms=[]
        for radius in RADII:
            support=1/(1+(s.d[:,:,sl]/radius)**4)
            delta=support-support[:,:1]
            gains.append((np.maximum(delta,0)*w[:,None]).sum(2))
            harms.append((np.maximum(-delta,0)*w[:,None]).sum(2))
        up=np.stack(gains,2);down=np.stack(harms,2)
        trials.append((up,down,total))
    return trials

def combine(trials,sl=True,dst=True):
    yes=0.;no=0.;unknown=1.;linear=0.;count=0.
    for gain,harm,total in trials:
        den=(total+(1. if sl else 0.)).clip(1.e-10)
        b=gain/den;d=harm/den;u=1-b-d
        yes=yes*(1-d)+unknown*b
        no=no*(1-b)+unknown*d
        unknown=unknown*u
        linear+=b-d;count+=1.*(total>0)
    conflict=(1-yes-no-unknown).clip(0,1)
    # Yager, with equal utility for unresolved preference in either direction.
    diff=yes-no if dst else linear/count.clip(1)
    return NS(diff=diff,conflict=conflict)

def signals(s,x,r):
    # Separate evidence for the 200-km decision and potential damage elsewhere.
    gain=r.diff@np.array([.1,.2,.4,.2,.1])
    broad=r.diff[:,:,3:].min(2)
    mid=r.diff[:,:,2]
    strength=x.region.sum(2)
    both=x.flags.sum(2)
    masks=dict(shared=(both>=2),regional=(strength>=2)&(strength>strength[:,:1]),
               one_named=x.flags[:,:,1]&x.region[:,:,0],
               hierarchy=x.flags[:,:,2]&(strength>=2),
               # Incumbent has no close witnesses outside one family.
               orphan=(both[:,:1]<2)&(strength>=2)&(both>=1))
    return NS(gain=gain,broad=broad,mid=mid,masks=masks)

def selection(s,x,sig,gate,band,ratio,cut):
    keep=s.valid&sig.masks[gate]&(x.log>np.log(ratio))&(sig.broad>=-.025)
    if band=='far':keep&=s.gap>750
    if band=='mid':keep&=(s.gap>25)&(s.gap<=750)
    if band=='all':keep&=s.gap>25
    gain=sig.gain+.02*x.log.clip(-5,5)
    valid=keep&(gain>cut)&(sig.mid>0)
    return np.where(valid,gain,0).argmax(1)

def scan(ds):
    m,p=freeze(ds);s=state(ds,m)
    x=context45(ds,s);tr=relation(ds,s,x)
    sig=signals(s,x,combine(tr))
    truth=hits(ds,p);d=geo(s.q,load(ds)[0].gt[:,None])
    # Labels below are only for reporting fixed proposals.
    dif=(d[:,:,None]<=RADII).astype(np.int8)-truth[:,None]
    out={}
    for gate in sig.masks:
        for band in ['far','mid']:
            for ratio in [1,5,20,50]:
                for cut in [.05,.15,.3]:
                    j=selection(s,x,sig,gate,band,ratio,cut)
                    out[gate,band,ratio,cut]=np.r_[(j>0).sum(),dif[s.r.i,j].sum(0)]
    print(ds,flush=True)
    return out

if __name__=='__main__':
    data=[scan(ds) for ds in sets]
    allz={k:np.stack([r[k] for r in data]) for k in data[0]}
    for band in ['far','mid']:
        for k,z in sorted([(k,z) for k,z in allz.items() if k[1]==band],
                          key=lambda t:(t[1][:3,3].sum()+.25*t[1][:3,1:].sum()),reverse=True)[:6]:
            print(k,z[:,0],z[:,1:].sum(1),z[:,3],z[3,1:])
