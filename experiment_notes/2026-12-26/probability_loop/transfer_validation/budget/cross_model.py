"""Only pre-X signals enter observation_value. Coordinates in km, no fitted parameters."""
import numpy as np
from stopping import voi

def revise(anchor,stop,paid,sgap,agap,pre,post,qa,ba,kind='guard'):
    # If verification proposes a move across regions, require at least
    # as much independent Qwen3 support as the unverified answer.
    if kind=='old':return paid
    if kind=='joint':
        protect=(agap>1500)&(qa>=2)&(ba>=1)&(qa>post)
    elif kind=='central':
        protect=(agap>750)&(qa>=2)&(ba>=1)&(qa>post)
    else:protect=False
    out=np.where(protect,anchor,paid)
    return np.where((sgap>2500)&(pre>post),stop,out)

def observation_value(d,ag,city,av,vg,specific,gdist,prior,mode='bayes',reliability=.8):
    # d and gdist are distances from the medoid and the geocoded city to
    # three Qwen2.5 and three Qwen3 coordinates, in that order.
    # G and V come from the same model family. Cap their combined weight.
    local=(d<=25).sum(1)==6
    support=(d<=200).sum(1)
    fine=local&city&(ag<=25)
    val=0.
    for radius in (200,750,2500):
        near=d<=radius
        n=near[:,:3].sum(1)
        m=near[:,3:].sum(1)
        r=(gdist[:,3:]<=radius).sum(1)
        u=(d[:,:3]<1.e5).sum(1)
        w=(d[:,3:]<1.e5).sum(1)
        # SL with two units of prior, fuse unassigned and conflicting
        # mass into uncertainty (Yager). Condition on the paid hierarchy.
        a=(n+city*(ag<=radius)+specific*(av<=radius))/(u+city*1.+specific+2)
        b=(u-n+city*(ag>radius)+specific*(av>radius))/(u+city*1.+specific+2)
        c=m/(w+2)
        f=(w-m)/(w+2)
        p=.5*(1+a*c+a*(1-c-f)+(1-a-b)*c-b*f-b*(1-c-f)-(1-a-b)*f)
        # A move away from strong Q3 support is usually vetoed. Treat
        # correlated or vetoed observations as uninformative erasures.
        open_=(ag>radius)&(ag<1e5)
        strength=(m+1)/(w+2)
        echo=np.where(open_,np.maximum(m-r,0)/(w+2),0.)
        availability=1.-echo
        if mode=='conflict':availability=1.-np.where(open_,abs(m-r)/(w+2),0.)
        if mode=='switch':availability=np.where(open_&(m>r)&(radius==2500),0.,1.)
        if mode=='pooled':availability=np.ones_like(p)
        if mode=='independent':availability=1.-strength*.5
        gain=voi(p,reliability)
        if mode=='flat':gain=np.full_like(p,reliability-.5)
        if mode=='risk':gain=p*(1-p)
        if mode=='brier':
            px=p*reliability+(1-p)*(1-reliability)
            gain=(p*(1-p)*(2*reliability-1))**2/(px*(1-px))
        conflict=city&(ag>radius)
        alt=np.where(conflict,1.,np.where(~city,.5,0.))
        val=val+gain*availability*alt*(1 if radius==200 else .5)
    return val+fine*(reliability-.5)+.01*(prior-4*city)

def diagnostic(d,ag,city,av,vg,specific,gdist,prior,mode='diagnostic',reliability=.8):
    # Hidden event: medoid region is preferable to the proposed alternative.
    # G is the 7B proposal. Treat a repeated 7B answer as a third, erased
    # observation when the decision would reject that displacement anyway.
    a=(d[:,3:]<=2500).sum(1)
    g=(gdist[:,3:]<=2500).sum(1)
    far=ag>2500
    open_=ag>200
    fine=(d.max(1)<=25)&city&(ag<=25)
    n=(d[:,3:]<1e5).sum(1)
    v=(d[:,:3]<1e5).sum(1)
    total=0.
    for r,w in [(200,1.),(750,.5),(2500,.5)]:
        q=(d[:,3:]<=r).sum(1)
        c=(d[:,:3]<=r).sum(1)
        belief=(q+1)/(n+2)
        other=(c+1)/(v+2)
        if mode=='mean':p=.5*(belief+other)
        else:
            # discount the 7B direct evidence by the probability of echo
            # from that family. Unassigned mass has a 1/2 base rate.
            p=.5*belief+.25*other+.25*(ag<=r)
        if mode=='flat2':p=np.full_like(p,.5)
        gain=(voi(p,reliability)+voi(.5,reliability))*.5
        total+=w*gain*(ag>r)
    factor=np.where(city,1.,.5)
    if mode=='gate':abstain=np.where(far&(a>g),.75,0.)
    elif mode=='smooth':abstain=np.where(far,np.maximum(0,(a-g)/(n+1)),0.)
    elif mode=='soft':abstain=np.where(far&(a>g),.5,0.)
    elif mode=='near':abstain=np.where(far&(a>g),.875,0.)
    elif mode=='v':abstain=np.where(far&(a>g),.75,0.)+.2*(specific&(vg>750))
    elif mode=='inside':abstain=np.where((ag>750)&(a>g),.75,0.)
    elif mode=='blind':abstain=np.where(far,.75,0.)
    else:abstain=np.where(far&(a>g),.75,0.)
    return total*(1.-abstain)*factor+fine*(reliability-.5)+.01*(prior-4*city)
