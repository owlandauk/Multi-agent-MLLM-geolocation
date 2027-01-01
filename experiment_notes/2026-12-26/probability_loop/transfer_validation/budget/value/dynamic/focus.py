from experiment import *

def upfront(b):
    # Front-load high priority V from the previous policy for a paid pilot.
    return b.vscore>=0.12

def calibrate_v(b,pilot,m=None,grouped=True):
    # Change in odds estimated from observed V alone. Unqueried rows are hidden.
    h=b.ctx[:,0] if grouped else np.zeros(len(b.i),int)
    gp=h[pilot]
    w=np.ones(len(gp)) if m is None else m[pilot]
    obs=np.bincount(gp*6+b.z[pilot],weights=w,minlength=14*6).reshape(14,6)
    exp=np.stack([np.bincount(gp,weights=w*v,minlength=14) for v in b.p[pilot].T],1)
    factor=(obs+1)/(exp+1)
    p=b.p*factor[h]
    return p/p.sum(1,keepdims=True)

def utility(b,kind):
    # Return X benefit if V is skipped or observed, and V immediate benefit.
    y=b.stats
    if kind=='signed':return y[:,:,14],y[:,:,15],y[:,:,16]
    if kind=='opportunity':return y[:,:,17],y[:,:,18],y[:,:,19]
    if kind=='local':return y[:,:,0]-y[:,:,1],y[:,:,6]-y[:,:,7],y[:,:,13]
    if kind=='new':return y[:,:,5],y[:,:,11],y[:,:,12]
    if kind=='refine':return y[:,:,0]-y[:,:,5],y[:,:,6]-y[:,:,11],y[:,:,13]
    if kind=='shift':return y[:,:,1],y[:,:,7],y[:,:,13]
    if kind=='union':return y[:,:,0],y[:,:,6],y[:,:,13]
    raise ValueError(kind)

def value(b,p,kind,price,scale,prior=False):
    a,c,v=utility(b,kind)
    pre=b.ranks[:,0,0] if prior else np.zeros(len(b.i))
    skip=(p*a).sum(1)*scale+pre
    skip=np.where(b.eligible[:,0],skip,0)
    see=c*scale+pre[:,None]
    q,now=bellman(p,skip,v*scale,see,price)
    x=np.stack([skip,see[b.i,b.z]],axis=1)
    if prior:x[:,1]+=b.ranks[:,1,0]-pre
    return q,now,x

def test(b):
    base=b.ranks[:,:,0]
    def run(q,x=base):
        return evaluate(b,b.vscore+q,x)
    result={'dv':run(0.)}
    pl=upfront(b)
    p=calibrate_v(b,pl,grouped=False)
    for k in ('signed','opportunity','new','local','refine','shift','union'):
        q,now,x=value(b,p,k,0.01,.1)
        for tag,arg in [('q',q),('my',now),('f',q-now)]:
            result[k+tag]=run(100*pl+arg)
        for beta in (.1,-.1):
            result[k+str(beta)]=run(0.,base+10*beta*x)
    return result

if __name__=='__main__':display(sweep(test))
