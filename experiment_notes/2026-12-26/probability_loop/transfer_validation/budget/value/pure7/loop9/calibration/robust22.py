from option22 import *
def robust(p,prior,price,mode='low',rho=.5):
    later=prior[:,None]*np.array([1.,1.,.25,.5,.5,1.,1.,1.])
    flow=np.maximum(later-price[:,None],0)-np.maximum(prior-price,0)[:,None]
    ev=(p*flow).sum(1)
    if mode=='low':return (1-rho)*ev+rho*flow.min(1)
    if mode=='std':return ev-rho*np.sqrt((p*(flow-ev[:,None])**2).sum(1))
    # Worst rho of predictive outcomes, tie-insensitive.
    order=np.argsort(flow,axis=1)
    mass=np.take_along_axis(p,order,axis=1)
    w=np.minimum(mass,np.maximum(0,rho-mass.cumsum(1)+mass))
    return (w*np.take_along_axis(flow,order,axis=1)).sum(1)/rho
def series(b,p,q,now,n):
    out={'base':(q,now,n)}
    prior=n[:,0]
    price=.5+.25*selector(b,p)['agree']
    for mode in ('low','std','cvar'):
        for rho in [.25,.5,.75]:
            cont=robust(p,prior,price,mode,rho)
            out[mode,rho]=now+.2*cont,now,n
    return out
if __name__=='__main__':
    for key,a in study(series).items():
        print(key,a[:,:5].sum(1),a[:,5],a[-1,:5])
