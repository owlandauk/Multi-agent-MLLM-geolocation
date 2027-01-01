"""Finite two-stage routing. No truth or predictions of other models in any policy."""
from corroborate7 import *
from functools import lru_cache

@lru_cache(maxsize=6)
def cohort7(name):
    return enrich(load7(name),name)

def obs(b):
    # The predicted variable is the type of V response, never correctness.
    i,a,d=b.i,b.a,b.D[:,:8,:8]
    agree=(d[i,a,7]<=750)
    echo=(d[:,6,7]<=750)
    return np.select([~b.spec[:,7],~b.text[:,7],agree&echo,agree,echo,
                      d[:,7,:6].min(1)<=750,b.conf[:,0]>=.7],[0,1,2,3,4,5,6],7)

def pre(b):
    D=b.D[:,:7,:7]; i=b.i; a=b.a
    d=D[i,a]
    short=(d[:,:6]<=750).sum(1)
    g=d[:,6]
    band=np.searchsorted([25,200,750,2000,2500,5000],g)
    strong=b.text[:,6].astype(int)+2*b.spec[:,6]
    mode=band*4+strong
    detail=mode*3+np.searchsorted([2,4],short)
    mass=popularity(b.co[:,:7])[i,a]
    geo=detail*2+(mass>.15)
    return np.column_stack([mode,detail,geo,geo*2+(b.text[:,:6].sum(1)>3)])

def freqbank(x,z,y,query,strength=24):
    hist=np.zeros((len(x),8,y.shape[1]+1))
    hist[np.arange(len(x)),z,0]=1
    hist[np.arange(len(x)),z,1:]=y
    mass=hist.mean(0)
    for j in range(x.shape[1]):
        block=np.zeros((1+max(x[:,j].max(),query[:,j].max()),8,y.shape[1]+1))
        np.add.at(block,x[:,j],hist)
        counts=block[query[:,j]]
        mass=(counts+strength*mass)/(counts[:,:,0].sum(1)[:,None,None]+strength)
    p=mass[:,:,0]
    assert np.allclose(p.sum(1),1)
    return p,mass[:,:,1:]/p.clip(1e-12)[:,:,None]

@lru_cache(maxsize=3)
def history7(name):
    b=cohort7(name)
    return pre(b),b.f,obs(b),reward(b.D,outcomes(b,0,0),b.spec),b.group

@lru_cache(maxsize=6)
def forecast(name):
    b=cohort7(name)
    src=[ds for ds in DEV if ds!=(name if name in DEV[:2] else 'original')]
    h,x,z,r,g=map(np.concatenate,zip(*(history7(ds) for ds in src)))
    exc=b.group if name in DEV[:2] else np.load(ref.ROOT/'yfcc26k.npz')['group']
    keep=~np.isin(g,exc)
    assert not np.intersect1d(g[keep],exc).size
    args=(z[keep],r[keep])
    old,_=freqbank(x[keep],*args,b.f)
    p,u=freqbank(h[keep],*args,pre(b))
    return p,u,old

def solve(p,u,z,base,price,scale,extra=None):
    now=(p*u[:,:,0]).sum(1)
    skip=(p*u[:,:,1]).sum(1)
    later=u[:,:,2]
    cont=(p*np.maximum(later-price,0)).sum(1)-np.maximum(skip-price,0)
    ranks=np.column_stack([skip,later[np.arange(len(p)),z]])
    return base+scale*(now+cont),base+scale*now,ranks

def policy7(b,p,u,sl=True,dst=True,mode='ratio',scale=.2,price=.5):
    base=immediate(b,sl,dst)
    r=u[:,:,:3]+.25*u[:,:,3:6]+.5*u[:,:,6:9]
    # The opportunity for correction peaks when G and the direct consensus
    # occupy different regions. Conditional response types discount redundancy.
    D=b.D[:,:7,:7];d=D[b.i,b.a,6]
    gap=1/(1+(2000/np.maximum(d,1))**2)
    if mode=='step':gap=(d>=2000).astype(float)
    if mode=='mix':gap=.5*(gap+(d>=2000))
    if mode=='proxy':return solve(p,r,obs(b),base,.01,scale)
    after=np.array([1.,1.,.25,.5,.5,.9,1.,1.])
    if mode=='echo':after[3:5]=.9
    if mode=='repeat':after[4]=1.
    if mode=='all':after[:]=1.
    if mode=='sharp':after[3:5]=.25
    value=r.copy()
    value[:,:,1]=gap[:,None]
    value[:,:,2]=gap[:,None]*after
    if mode=='blend':value[:,:,1:]+=.5*r[:,:,1:]
    return solve(p,value,obs(b),base,price,scale)

def scores(name):
    b=cohort7(name)
    p,u,old=forecast(name)
    i=b.i;z=obs(b)
    def calibrate(prob):
        return [((prob-np.eye(8)[z])**2).sum(1).mean(),-np.log(prob[i,z].clip(1.e-10)).mean()]
    print(name,'brier,nll',np.round([calibrate(v) for v in (old,p)],5))
    t=outcomes(b,1,1)
    ref=b.hit[i,choose(view(b))]
    out={}
    for mode in ('ratio','mix','echo','repeat','sharp','blend','step','all','proxy'):
        q,now,n=policy7(b,p,u,mode=mode)
        for tag,h in [('bell',q),('my',now)]:
            k=simulate(b,t,h,n)
            out[mode+tag]=(b.hit[i,k]-ref).sum(0)
    return out
if __name__=='__main__':
    data=[scores(name) for name in DEV]
    disp({k:np.stack([r[k] for r in data]) for k in data[0]})
