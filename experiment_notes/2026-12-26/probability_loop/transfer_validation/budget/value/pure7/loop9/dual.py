from policy9 import *
def dual_plan(b,p,u,sl=True,dst=True,mode='ratio',scale=.2,boost=0.,shadow=True):
    conf,conflict,g,city=feature(b,sl,dst)
    base=immediate(b,sl,dst)
    gap=1/(1+(2000/np.maximum(g,1))**2)
    if mode=='broad':gap=1/(1+(2500/np.maximum(g,1))**2)
    if mode=='local':gap=1/(1+(1250/np.maximum(g,1))**2)
    direct=b.D[b.i,b.a,:6]
    alt=(direct>2500).sum(1)/6
    unknown=(~b.text[:,:6]).mean(1)
    if mode=='text':alt=unknown
    if mode=='conflict':alt=conflict
    if mode=='opinion':alt=1-conf
    if mode=='support':alt=alt*(~city)
    skip=gap+boost*alt
    decision=np.array([1.,1.,.25,.5,.5,1.,1.,1.])
    if mode=='hard':decision[3:5]=.25
    if mode=='soft':decision[3:5]=.75
    if mode=='reliability':decision[1]=.75
    later=skip[:,None]*decision
    gain=u[:,:,0]+.25*u[:,:,3]+.5*u[:,:,6]
    today=base+scale*(p*gain).sum(1)+first_wave(b)*5
    def solve(price):
        cont=(p*np.maximum(later-price,0)).sum(1)-np.maximum(skip-price,0)
        q=today+scale*cont
        return q
    lo=0;hi=skip.max()
    if shadow:
        for _ in range(12):
            price=(hi+lo)/2.
            q=solve(price)
            bought=q>=np.partition(q,len(q)-b.vlim)[len(q)-b.vlim]
            mass=(p[bought]*(later[bought]>price)).sum()+(skip[~bought]>price).sum()
            if mass>b.nlim:lo=price
            else:hi=price
    else:price=.5
    ranks=np.column_stack([skip,later[b.i,obs(b)]])
    return solve(price),today,ranks,price
def scan2(name):
    b=cohort7(name);t=table(name);i=b.i
    p,u,_=forecast(name);post=updated(b,p)
    z=t[2*b.v+b.paid,i]
    out={}
    for mode in ('ratio','hard','soft','reliability','broad','local','text','conflict','opinion','support'):
        for boost in ([0.,.5] if mode not in ['text','conflict','opinion','support'] else [.25,.5]):
            q,now,n,price=dual_plan(b,post,u,mode=mode,boost=boost)
            k=simulate(b,t,q,n)
            simple=simulate(b,t,now,n)
            out[mode+str(boost)]=np.r_[score(b,k,z),score(b,k,simple).sum()]
    return out
if __name__=='__main__':
    data=[scan2(name) for name in DEV]
    disp({k:np.stack([r[k] for r in data]) for k in data[0]})
