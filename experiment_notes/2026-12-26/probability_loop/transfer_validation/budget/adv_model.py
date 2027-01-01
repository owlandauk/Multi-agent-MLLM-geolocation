"""One-step belief lookahead on eight visible location hypotheses, training free."""
import numpy as np
from cross_final import information
R=(1,25,200,750,2500)

def normalize(x):
    return x/np.maximum(x.sum(-1,keepdims=True),1.e-10)

def geometry(D,a,city,specific,street):
    # D contains six direct points, G and the optionally acquired V, never X.
    n=len(a)
    i=np.arange(n)
    valid=np.diagonal(D,axis1=1,axis2=2)<1e5
    da=D[i,a]
    ag=da[:,6]
    av=da[:,7]
    norm=(da[:,:6]<=200).sum(1)
    votes=(D[:,:,:6]<=200).sum(2)
    qvotes=(D[:,:,3:6]<=2500).sum(2)
    qa=qvotes[i,a]
    ba=(da[:,:3]<=2500).sum(1)
    shift=(qa>=2)&(ba>=2)
    # Local projection of the frozen terminal on the X-eligible set.
    ii=i[:,None]
    X=np.arange(8)[None,:]
    A=a[:,None]
    ad=D[ii,A,X]
    anchor_cost=np.where(valid[:,None,:],D,0.)
    cost=anchor_cost[:,:,:6].sum(2)+anchor_cost[:,:,7]
    cost=cost[:,None,:]+anchor_cost
    allowed=valid[:,None,:]&((X[:,None,:]!=6)|(X[:,:,None]==6))
    h=np.argmin(np.where(allowed,cost,np.inf),axis=2)
    H=np.where((D[ii,A,h]>25)&(D[ii,X,h]<750),h,A)
    vg=D[:,6,7]
    backed=(city&(vg<=100))|((D[:,7,:6]<=100).sum(1)>=2)
    active=specific[:,None]
    def choose(b,paid):
        dg=D[ii,b,6]
        dv=D[ii,b,7]
        dx=D[ii,b,X]
        j=np.where(city[:,None]&(dg<=500),6,b)
        j=np.where(paid&(dx<=200),X,j)
        j=np.where(active&(dv<=200),7,j)
        j=np.where(paid&city[:,None]&(D[:,6,:]<=500)&(dg>1000)&(dx>1000),X,j)
        j=np.where(street[:,None]&(dv>200)&(dv<=500)&(backed[:,None]|(paid&(D[:,7,:]<=100))),7,j)
        ok=city&(ag>200)
        j=np.where(paid&ok[:,None]&(ad>200)&(j!=7)&(D[ii,j,X]>200)&(votes>=norm[:,None]),X,j)
        j=np.where((j==6)&(ok&(ag<=500)&(norm>=3))[:,None],A,j)
        weak=city&(ag<=25)&(av>25)&(D[:,7,:6].min(1)>100)
        return np.where((j==7)&weak[:,None],6,j)
    stop=choose(A,False)
    k=choose(H,True)
    k=np.where((D[ii,stop,k]>2500)&(qvotes[ii,stop]>qvotes[ii,k]),stop,k)
    def guard(j):return np.where(shift[:,None]&(D[ii,j,A]>1500)&(qa[:,None]>qvotes[ii,j]),A,j)
    return valid,guard(stop)[:,0],guard(k)

def model(D,a,city,specific,street,prior):
    assert D.shape==(len(a),8,8)
    i=np.arange(len(a))
    da=D[i,a]
    d=da[:,:6]
    ag=da[:,6]
    pivot=information(d,ag,city,D[:,6,:6],prior,'pivot')
    neutral=information(d,ag,city,D[:,6,:6],prior,'neutral')
    valid,s,w=geometry(D,a,city,specific,street)
    # Beliefs distributed between the two model families. Give one total
    # vote to the two correlated auxiliary observations.
    weight=np.array([1.,1.,1.,1.,1.,1.,.5,.5])*valid
    weight[:,6]*=city
    weight[:,7]*=specific
    mu=normalize(weight)
    # Marker outcomes correspond to X matching any one visible hypothesis.
    prior_x=normalize(weight*np.array([2,1,1,1,1,1,2,1]))
    delta=D[i[:,None],w]
    ds=D[i,s][:,None,:]
    sep=D[i[:,None],s[:,None],w]
    scores=dict(pivot=pivot,neutral=neutral)
    util=sum(1/(1+(D/r)**2) for r in R)/5.
    U=util[i[:,None],w]-util[i,s][:,None,:]
    # Joint P(Y,X), independent echo and informative location channels.
    echo=mu[:,:,None]*prior_x[:,None,:]
    kernel=normalize((.5*(1/(1+(D/200)**2)+1/(1+(D/750)**2)))*prior_x[:,None,:])
    signal=mu[:,:,None]*kernel
    # Do not assume a repeated draw certifies sub-km accuracy.
    noise=(echo.swapaxes(1,2)*U).sum((1,2))
    clean=(signal.swapaxes(1,2)*U).sum((1,2))
    opportunity=(prior_x*(sep>200)).sum(1)
    for k,rel in [('low',.25),('even',.5),('high',.75)]:
        scores[k]=(1-rel)*noise+rel*clean
    scores.update(spread=opportunity,payoff=clean,noise=noise,
                  impact=(prior_x*(sep>750)).sum(1),diverse=(prior_x*(sep>2500)).sum(1))
    # Bayes reduction in risk with re-optimization over all visible sites.
    stop=(util*mu[:,None,:]).sum(2).max(1)
    post=(.5*(signal+echo)).swapaxes(1,2)@util
    scores['evsi']=post.max(2).sum(1)-stop
    return scores

def routes(D,a,city,specific,street,prior):
    z=model(D,a,city,specific,street,prior)
    near=D[np.arange(len(a)),a,:6]<=200
    majority=near.sum(1)>=4
    both=near[:,:3].any(1)&near[:,3:].any(1)
    # Discount a potentially redundant draw. Keep the same frozen rank
    # for the first stage and adjust only the stop/verify comparison.
    def adjust(strong):
        return np.where(strong,2*z['payoff'],z['low'])
    bonus=adjust(majority)
    return dict(pivot=z['pivot'], neutral=z['neutral'],
                majority=z['pivot']+bonus,
                independent=z['pivot']+adjust(both),
                # Controls share the same simulated actions. One counts moves,
                # another replaces the latent signal channel with repetition.
                moves=z['neutral']+.2*z['spread'],
                echo=z['pivot']+np.where(majority,2.,1.)*z['noise'],
                constant=z['neutral']+bonus,
                accuracy=z['pivot']+z['low'],
                action=z['pivot']+.2*z['spread'],
                agreement=z['pivot']+.5*(bonus+adjust(both)))
