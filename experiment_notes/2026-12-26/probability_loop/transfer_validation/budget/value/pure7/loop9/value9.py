from dual import *
def utility9(b,p,u,sl=True,dst=True,mode='linear',gain=.25,scale=.2,boost=.25):
    conf,conflict,g,city=feature(b,sl,dst)
    base=immediate(b,sl,dst)
    gap=1/(1+(2000/np.maximum(g,1))**2)
    direct=b.D[b.i,b.a,:6]
    alt=(direct>2500).sum(1)/6
    skip=gap+boost*alt*(~city)
    decision=np.array([1.,1.,.25,.5,.5,1.,1.,1.])
    later=skip[:,None]*decision
    forecast=u[:,:,0]+.25*u[:,:,3]+.5*u[:,:,6]
    expected=(p*forecast).sum(1)
    # Separate predictable overlap from resolution contingent on what V reveals.
    if mode=='linear':forecast+=gain*(skip[:,None]-later)
    elif mode=='prior':forecast+=gain*(gap[:,None]-later)
    elif mode=='novel':forecast+=gain*later
    elif mode=='independent':forecast+=gain*np.array([0.,0.,0.,0.,.5,1.,1.,1.])
    elif mode=='unknown':forecast+=gain*np.array([0.,0.,0.,1.,1.,1.,1.,1.])
    elif mode=='echo':forecast-=gain*np.array([0.,0.,1.,1.,1.,0.,0.,0.])
    elif mode=='none':forecast*=0
    elif mode=='entropy':forecast+=gain*(1.-p)
    elif mode=='redundancy':forecast+=gain*(skip[:,None]-later)*(1-conflict[:,None])
    elif mode=='complement':forecast+=gain*(skip[:,None]-later)*conflict[:,None]
    elif mode=='confidence':forecast+=gain*(skip[:,None]-later)*conf[:,None]
    elif mode=='fresh':forecast+=gain*gap[:,None]*np.array([0.,0.,0.,1.,1.,1.,1.,1.])
    price=.5
    cont=(p*np.maximum(later-price,0)).sum(1)-np.maximum(skip-price,0)
    today=base+scale*(p*forecast).sum(1)+first_wave(b)*5
    ranks=np.column_stack([skip,later[b.i,obs(b)]])
    return today+scale*cont,today,ranks
def scan(name):
    b=cohort7(name);t=table(name);i=b.i
    p,u,_=forecast(name);post=updated(b,p)
    z=t[2*b.v+b.paid,i]
    out={}
    for mode in ('linear','prior','novel','independent','unknown','echo','none','entropy','redundancy','complement','confidence','fresh'):
        for gain in [.5,1.]:
            q,now,n=utility9(b,post,u,mode=mode,gain=gain)
            k=simulate(b,t,q,n)
            simple=simulate(b,t,now,n)
            out[mode+str(gain)]=np.r_[score(b,k,z),score(b,k,simple).sum()]
    return out
if __name__=='__main__':
    data=[scan(name) for name in DEV]
    disp({k:np.stack([r[k] for r in data]) for k in data[0]})
