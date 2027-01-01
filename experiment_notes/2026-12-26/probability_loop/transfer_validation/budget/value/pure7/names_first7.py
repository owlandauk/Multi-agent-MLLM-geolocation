from pilot7 import *
def event(b):
    # Outcomes conditional on the name purchase. No V is available here.
    D=b.D;i=b.i;a=b.a
    ng=((D[:,6,9:]<=200)&b.spec[:,9:]).sum(1)
    na=(D[i,a,9:]<=750).sum(1)
    far=(D[:,6,9:]<=750).sum(1)
    seen=b.text[:,9:].sum(1)
    return np.select([seen==0,(ng>=3)&(na<2),(na>=3)&(ng==0),
                       (na>=1)&(ng>0),ng>=1,na>=1,far>=2],[0,1,2,3,4,5,6],7)

def histnames(ds):
    b=cohort7(ds)
    x,_,_,r,g=history7(ds)
    return x,event(b),r,g

@lru_cache(maxsize=6)
def prediction(ds):
    b=cohort7(ds)
    src=[s for s in DEV if s!=(ds if ds in DEV[:2] else 'original')]
    h,z,r,g=map(np.concatenate,zip(*(histnames(s) for s in src)))
    exc=b.group if ds in DEV[:2] else np.load(ref.ROOT/'yfcc26k.npz')['group']
    keep=~np.isin(g,exc)
    assert not np.intersect1d(g[keep],exc).size
    return freqbank(h[keep],z[keep],r[keep],pre(b))

def name_policy(b,p,u,sl=True,dst=True,mode='absent',scale=.05,price=.09):
    i=b.i; a=b.a; d=b.D[i,a,6]; base=immediate(b,sl,dst)
    h=1/(1+(2000/np.maximum(d,1))**2)
    if mode=='confirm':pen=np.array([1.,1.,1.,0.,0.,.5,.5,.5])
    elif mode=='mix':pen=np.array([1.,.5,1.,0.,0.,.75,.75,.75])
    elif mode=='conflict':pen=np.array([1.,0.,1.,-.5,0.,.5,1.,1.])
    elif mode=='missing':pen=np.array([1.,0.,.5,0.,0.,.5,.5,.5])
    else:pen=np.array([1.,0.,1.,0.,0.,1.,1.,1.])
    if mode=='prior':h=.5*h+.5*(d>=2000)
    # First action N, then optional V. N is less useful when G and A agree.
    now=.12*h
    if mode=='move':now+=.05*(p*u[:,:,4]).sum(1)
    if mode=='gain':now+=.05*(p*u[:,:,1]).sum(1)
    later=base[:,None]-scale*pen
    continuation=(p*np.maximum(later-price,0)).sum(1)-np.maximum(base-price,0)
    post=np.column_stack([base,later[i,event(b)]])
    return now+continuation,now,post

def flip(t):
    return t[[0,2,1,3]]

def plan(b,t,q,n):
    buy=take(q,b.i>=0,b.tie,b.nlim)
    v=take(n[b.i,buy.astype(int)],b.i>=0,b.tie,b.vlim)
    return t[2*v+buy,b.i]
def evaluate7(ds):
    b=cohort7(ds);i=b.i
    p,u=prediction(ds)
    z=event(b)
    print(ds, 'N', np.round([((p-np.eye(8)[z])**2).sum(1).mean(),-np.log(p[i,z].clip(1.e-10)).mean()],4))
    t=outcomes(b,1,1)
    ref=b.hit[i,choose(view(b))]
    out={}
    for mode in ('absent','confirm','mix','conflict','missing','prior','move','gain'):
        q,now,n=name_policy(b,p,u,mode=mode)
        for tag,h in [('bell',q),('my',now)]:
            k=plan(b,t,h,n)
            out[mode+tag]=(b.hit[i,k]-ref).sum(0)
    return out
if __name__=='__main__':
    data=[evaluate7(name) for name in DEV]
    disp({k:np.stack([r[k] for r in data]) for k in data[0]})
