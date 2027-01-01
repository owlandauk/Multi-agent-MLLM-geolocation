from decision10 import *
def info_plan(b,p,u,sl=True,dst=True,mode='gini',alpha=.5,scale=.2,boost=.25):
    _,_,g,city=feature(b,sl,dst)
    base=immediate(b,sl,dst)
    direct=b.D[b.i,b.a,:6]
    alt=(direct>2500).sum(1)/6
    skip=1/(1+(2000/np.maximum(g,1))**2)+boost*alt*(~city)
    decision=np.array([1.,1.,.25,.5,.5,1.,1.,1.])
    later=skip[:,None]*decision
    forecast=u[:,:,0]+.25*u[:,:,3]+.5*u[:,:,6]
    bonus=1.-p
    if mode=='entropy':bonus=-np.log(p.clip(1e-8))/np.log(p.shape[1])
    if mode=='focus':bonus=(1.-p)*np.array([0.,.5,1.,1.,1.,1.,1.,1.])
    if mode=='new':bonus=(1.-p)*later
    if mode=='mix':bonus=.5*(1.-p+later)
    if mode=='uncertain':bonus=(1.-p)*skip[:,None]
    if mode=='balanced':bonus=.5*(1.-p+skip[:,None])
    if mode=='relevant':bonus=(1.-p)*(1.-later)
    if mode=='only':forecast*=0
    forecast+=alpha*bonus
    price=.5
    cont=(p*np.maximum(later-price,0)).sum(1)-np.maximum(skip-price,0)
    today=base+scale*(p*forecast).sum(1)+first_wave(b)*5
    ranks=np.column_stack([skip,later[b.i,obs(b)]])
    return today+scale*cont,today,ranks

def scan10(ds):
    b=cohort7(ds)
    p,u,_=forecast(ds);post=updated(b,p)
    i=b.i;reference=decide(visible(b))
    out={}
    for s,d in product([0,1],repeat=2):
        t=restore(b,table(ds,s,d),s,d)
        tag=str(s)+str(d)
        for mode in ('gini','entropy','focus','mix','new','uncertain','balanced','relevant','only'):
            for alpha in [.25,.5,1.]:
                q,now,n=info_plan(b,post,u,s,d,mode,alpha)
                for label,h in [('1',q),('0',now)]:
                    out.setdefault((mode,alpha),{})[tag+label]=score(b,simulate(b,t,h,n),reference)
    return out

def effects(y):
    delta=[np.mean([y[k[:m]+'1'+k[m:]].sum()-y[k[:m]+'0'+k[m:]].sum() for k in ['00','01','10','11']]) for m in range(3)]
    return np.array(delta)
if __name__=='__main__':
    data=[scan10(ds) for ds in DEV]
    for key in data[0]:
        eff=np.stack([effects(d[key]) for d in data])
        full=np.stack([d[key]['111'] for d in data])
        if (eff>0).sum()>=7: print(key,full.sum(1),eff.ravel())
