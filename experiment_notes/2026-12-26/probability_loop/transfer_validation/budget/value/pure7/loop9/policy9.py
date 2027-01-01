from robust9 import *
from evidence7 import opinion,combine

def final(b,s,sl=True,dst=True):
    return local9(s,*stage9(b,s,sl,dst,typ='prior'),'joint','all')

@lru_cache(maxsize=10)
def table(name,sl=True,dst=True):
    b=cohort7(name)
    return np.stack([final(b,visible(b,np.full(len(b.i),v,bool),np.full(len(b.i),n,bool)),sl,dst)
                     for v,n in product([False,True],repeat=2)])

def feature(b,sl,dst):
    D=b.D[:,:7,:7];i=b.i;a=b.a
    x=D[i,a,:6]
    city=b.spec[:,6]&b.text[:,6]
    direct=b.text[:,:6]
    # Opinions that a new geocode falls within the direct regional mode.
    freq=popularity(b.co[:,:7])
    w=(1.-freq[:,:6])*(.5+.5*direct)
    c=w.sum(1)
    problem=D[i,a,6]
    local=1/(1+(problem/750)**2)
    sub=opinion((w/(1+(x/750)**2)).sum(1),c,sl)
    g=opinion(local*(1.+city),1.+city,sl)
    conf=combine(sub,g,dst)
    conflict=sub[0]*g[1]+sub[1]*g[0]
    return conf,conflict,problem,city
def planner(b,p,u,sl=True,dst=True,mode='resolve',scale=.1,price=.5):
    conf,conflict,g,city=feature(b,sl,dst)
    base=immediate(b,sl,dst)
    gap=1/(1+(2000/np.maximum(g,1))**2)
    # V types are coarse, vague, both, A, G, another direct, novel strong, novel weak.
    same=np.array([0.,0.,1.,1.,1.,0.,0.,0.])
    echo=np.array([0.,0.,1.,0.,1.,0.,0.,0.])
    gain=u[:,:,0]+.25*u[:,:,3]+.5*u[:,:,6]
    if mode=='resolve':r=.5*same
    if mode=='echo':r=.5*echo
    if mode=='new':r=.5*(1-same)
    if mode=='agree':r=.25*same
    if mode=='city':r=.25*same+.25*echo
    if mode=='prob':r=.5*same*(1-conf[:,None])
    if mode=='conflict':r=.5*same*(1-conflict[:,None])
    if mode=='cost':r=.5*same*conflict[:,None]
    if mode=='risk':r=.5*same*conf[:,None]
    if mode=='coarse':r=np.array([.5,.5,.5,0.,0.,0.,0.,0.])
    skip=gap
    later=gap[:,None]*(1-r)
    cont=(p*np.maximum(later-price,0)).sum(1)-np.maximum(skip-price,0)
    today=base+scale*(p*gain).sum(1)
    priority=today+scale*cont
    first=first_wave(b)*5
    ranks=np.column_stack([skip,later[b.i,obs(b)]])
    return priority+first,today+first,ranks

def scan(name):
    b=cohort7(name);t=table(name);i=b.i
    p,u,_=forecast(name);post=updated(b,p)
    z=t[2*b.v+b.paid,i]
    out={}
    for mode in ('resolve','echo','new','agree','city','prob','conflict','cost','risk','coarse'):
        for sc in [.1,.2]:
            q,now,n=planner(b,post,u,mode=mode,scale=sc)
            k=simulate(b,t,q,n)
            simple=simulate(b,t,now,n)
            out[mode+str(sc)]=np.r_[score(b,k,z),score(b,k,simple).sum()]
    return out
if __name__=='__main__':
    data=[scan(name) for name in DEV]
    disp({k:np.stack([r[k] for r in data]) for k in data[0]})
