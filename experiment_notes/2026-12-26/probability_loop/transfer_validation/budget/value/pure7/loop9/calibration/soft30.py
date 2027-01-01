from option29 import *
from scipy.special import expit
def planning30(b,p,now,n,tau=.05,scale=.2,mix=1.):
    pilot=first_wave(b)
    prior=n[:,0]
    later=prior[:,None]*np.array([1.,1.,.25,.5,.5,1.,1.,1.])
    # Pilot purchases are irrevocable. Their observed marginal values,
    # together with forecast demand elsewhere, set a shadow price for N.
    base=.5+.25*selector(b,p)['agree']
    def continuation(cost):
        change=np.logaddexp(0.,(later-cost[:,None])/tau)
        return scale*tau*((p*change).sum(1)-np.logaddexp(0.,(prior-cost)/tau))
    lo=-1.;hi=2.
    for _ in range(13):
        price=(lo+hi)/2.
        cost=base+mix*(price-base)
        q=now+continuation(cost)
        v=q>=np.partition(q,len(q)-b.vlim)[len(q)-b.vlim]
        demand=expit((n[pilot,1]-price)/tau).sum()
        sel=v&~pilot
        demand+=(p[sel]*expit((later[sel]-price)/tau)).sum()
        demand+=expit((prior[~v]-price)/tau).sum()
        if demand>b.nlim:lo=price
        else:hi=price
    return q
def controls(b,words,p,q,now,n):
    yield 'current',q,now,n
    for tau in [.01,.05,.1]:
        for mix in [0.,.5,1.]:
            z=planning30(b,p,now,n,tau,mix=mix)
            yield (tau,mix),z,now,n
if __name__=='__main__':assess29(controls)
