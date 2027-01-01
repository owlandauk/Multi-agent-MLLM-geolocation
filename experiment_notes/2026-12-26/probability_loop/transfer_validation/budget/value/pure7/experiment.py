from spatial import *
from evidence7 import layers,estimates,resolve
from response import context,symbol,reward,prior,bellman
from functools import lru_cache

def terminal(s,mode='geo',sl=True,dst=True):
    z=layers(s)
    m,h,ex,c,fine,*_=z
    mid=m+h;far=m+2*h+4*c
    if mode.startswith('op'):
        p,q,e=estimates(s,z,sl,dst)
        mid+=2*p+q
    return resolve(s,z,mid,far,local=mode.endswith('loc'))

@lru_cache(maxsize=3)
def load7(name):
    b=extra(read(name),name)
    dd=b.D[:,:7,:7]
    b.f=context(dd,b.a,b.spec[:,6])
    b.z=symbol(b.D[:,:8,:8],b.a,b.spec[:,7])
    return b

def bank(b,mode,sl=True,dst=True):
    return np.stack([terminal(view(b,np.full(len(b.i),v,bool),np.full(len(b.i),n,bool)),mode,sl,dst)
                     for v in (False,True) for n in (False,True)])

@lru_cache(maxsize=18)
def reference(name,mode,sl=True,dst=True):
    b=load7(name)
    t=bank(b,mode,sl,dst)
    return b.f,b.z,reward(b.D,t,b.spec),b.group

def cross(name,b,mode,sl=True,dst=True):
    src=[ds for ds in DEV if ds!=(name if name in DEV[:2] else 'original')]
    f,z,r,g=map(np.concatenate,zip(*(reference(ds,mode,sl,dst) for ds in src)))
    excluded=b.group if name in DEV[:2] else np.load(ref.ROOT/'yfcc26k.npz')['group']
    keep=~np.isin(g,excluded)
    assert not np.intersect1d(g[keep],excluded).size
    return prior(f[keep],z[keep],r[keep],b.f)

def routes(b,q,n):
    v=take(q,b.i>=0,b.tie,b.vlim)
    buy=take(n[b.i,v.astype(int)],b.i>=0,b.tie,b.nlim)
    return 2*v+buy
def simulate(b,t,q,n):
    return t[routes(b,q,n),b.i]

def probe(name,mode):
    b=load7(name)
    t=bank(b,mode)
    p,u=cross(name,b,mode)
    i=b.i
    old=t[2*b.v+b.paid,i]
    assert np.array_equal(old,terminal(view(b),mode))
    y={'old':old}
    for j,k in enumerate(['signed','move','far']):
        q,now,skip,later=bellman(p,u[:,:,3*j:3*j+3])
        ns=np.column_stack([skip,later[i,b.z]])
        for tag,h in [('bellman',q),('myopic',now),('frozen',b.q[3])]:
            y[k+tag]=simulate(b,t,h,ns)
        # Replacing N by a different per-image policy does not change call counts.
        for scale in [.1,.5]:
            y[k+str(scale)]=simulate(b,t,b.q[3]+scale*q,ns)
    return {k:delta(b,v) for k,v in y.items()}

if __name__=='__main__':
    data=[probe(name,'oploc') for name in DEV]
    disp({k:np.stack([r[k] for r in data]) for k in data[0]})
