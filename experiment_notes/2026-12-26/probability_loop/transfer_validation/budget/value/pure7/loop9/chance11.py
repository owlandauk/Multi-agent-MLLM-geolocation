from locked11 import *
def price_grid(ds):
    b=cohort7(ds)
    p,u,_=forecast(ds);post=updated(b,p)
    i=b.i;reference=decide(visible(b))
    flag=selector(b,post)['agree']
    out={}
    D=b.D[:,:7,:7]
    observed=obs(b)[first_wave(b)]
    rho=np.mean(observed>=3)
    den=np.mean(observed<=1)
    for s,d in product([0,1],repeat=2):
        t=restore(b,table(ds,s,d),s,d)
        tag=str(s)+str(d)
        q,today,n=route11(b,post,u,s,d)
        skip=n[:,0]
        later=skip[:,None]*np.array([1.,1.,.25,.5,.5,1.,1.,1.])
        for mode,price in [('base',.5),('high',.6),('low',.4),('higher',.75),('lower',.25),
                           ('cost',1-b.nlim/len(i)),('joint',1.-post[:,:2].sum(1)),('inc',.5+.25*flag),
                           ('under',.5-.25*flag),('risk',.5*(1+rho)),('unc',.5*(1-rho)),('known',.5*(1+den))]:
            x=np.broadcast_to(price,(len(i),))
            cont=(post*np.maximum(later-x[:,None],0)).sum(1)-np.maximum(skip-x,0)
            qq=today+.2*cont
            for label,h in [('1',qq),('0',today)]:
                out.setdefault(mode,{})[tag+label]=score(b,simulate(b,t,h,n),reference)
    return out
if __name__=='__main__':
    data=[price_grid(ds) for ds in DEV]
    for key in data[0]:
        eff=np.stack([effects(d[key]) for d in data])
        full=np.stack([d[key]['111'] for d in data])
        now=np.stack([d[key]['110'] for d in data])
        print(key,full.sum(1),(full-now).sum(1),eff.min(),eff[:,2])
