from scenarios14 import *
def gen(b,p,u,q,now,n):
    out={'origin':(q,now,n)}
    prior=n[:,0]
    later=prior[:,None]*np.array([1.,1.,.25,.5,.5,1.,1.,1.])
    blind=(p*later).sum(1)
    uncertainty=selector(b,p)['agree']
    for price in ['current','neutral','median','equal','local']:
        if price=='current':cost=.5+.25*uncertainty
        if price=='neutral':cost=.5
        if price=='median':cost=np.partition(blind,len(blind)-b.nlim)[len(blind)-b.nlim]
        if price=='equal':cost=np.partition(prior,len(prior)-b.nlim)[len(prior)-b.nlim]
        if price=='local':cost=.5+.25*(1.-p[:,:2].sum(1))
        cost=np.broadcast_to(cost,prior.shape)
        extra=(p*np.maximum(later-cost[:,None],0)).sum(1)
        for frac in [0,.5,1.]:
            baseline=prior+frac*(blind-prior)
            cont=extra-np.maximum(baseline-cost,0)
            for scale in [.1,.2,.4]:
                full=now+scale*cont
                out[(price,frac,scale)]=full,now,np.column_stack([baseline,n[:,1]])
    return out
if __name__=='__main__':show(scenario_score(gen))
