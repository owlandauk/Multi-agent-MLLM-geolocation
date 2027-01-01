"""Estimate local address refinement probability from held-out photographers. No correctness labels."""
from signal52 import *
from scipy.spatial import cKDTree

def features52(b):
    d=b.D[b.i,b.a,:7]
    radii=np.array([.1,1.,25.,200.,750.])
    density=(d[:,:6,None]<=radii).mean(1)
    g=1/(1+(d[:,6,None]/radii)**2)
    raw=1/(1+(d[:,0,None]/radii)**2)
    town=distance(b.P[b.i,b.a])
    return np.nan_to_num(np.column_stack([density,.5*g,.5*raw,
       .5*b.spec[:,6],.5*b.text[:,6],.5*b.text[:,:6].mean(1),.5/(1+town)]))

def history52(ds):
    excl='complete' if ds=='disjoint' else ds
    block=source(excl)[0]
    rows=[]
    for src in sets[:3]:
        if src==excl: continue
        b=source(src)[0]
        ok=~(np.isin(b.tie,block.tie)|np.isin(b.group,block.group))
        assert not np.isin(b.tie[ok],block.tie).any() and not np.isin(b.group[ok],block.group).any()
        ix=b.i[ok]
        d=b.D[ix,b.a[ix],7]
        # Distinguish a street-scale refinement from a city-scale revision.
        u=(d>1)&(d<=25)&b.spec[ix,7]
        a=(d>25)&(d<=200)&b.spec[ix,7]
        rows.append((features52(b)[ok],event_n(b,ok)[ok],np.column_stack([u,a]),b.group[ok]))
    f,z,y,g=map(np.concatenate,zip(*rows))
    _,i,c=np.unique(g,return_counts=True,return_inverse=True)
    return f,z,y,1/np.sqrt(c[i.ravel()])

@lru_cache(None)
def predict52(ds):
    f,z,y,wt=history52(ds)
    x=features52(source(ds)[0])
    tree=cKDTree(f)
    prior=[];post=[]
    for lo in range(0,len(x),512):
        d,j=tree.query(x[lo:lo+512],k=min(len(f),128))
        w=wt[j]/(.1+d*d)
        w/=w.sum(1,keepdims=True)
        a=(w[...,None]*y[j]).sum(1)
        e=w[...,None]*(z[j,None]==np.arange(8))
        r=(np.einsum('ijk,ijl->ikl',e,y[j])+a[:,None,:]/8)/(e.sum(1)[...,None]+1/8)
        prior.append(a);post.append(r)
    return np.vstack(prior),np.vstack(post)

def update52(ds,w,kind):
    prior,cond=predict52(ds)
    m=np.array({'street':[1.,0.],'local':[.5,.5],'city':[0.,1.]}[kind])
    # One scale out of five with a conservative one-in-ten chance that a
    # local displacement produces a net hit. Zero mean change in prior utility.
    v=.02*(prior@ m)
    a=.02*(cond@ m)
    add=v-v.mean()
    new=w.tables.one[:,1]+add
    later=w.tables.later[1]+add[:,None]+a-(a*w.p[1]).sum(1,keepdims=True)
    return new,later

def policy52(ds,w,v,later,k=K):
    b=source(ds)[0];cap=quotas(ds,k)
    def apply(score,feedback=True):
        n=top(score,~w.pilot,b,cap[0])
        r=v.copy()
        if feedback:r[n]=later[b.i[n],event_n(b,n)[n]]
        vm=w.pilot|top(r,~w.pilot,b,cap[1]-int(w.pilot.sum()))
        r=n.astype(np.int8)+2*vm.astype(np.int8)
        assert budget(r)==cap and (r[w.pilot]>=2).all()
        return r
    h=w.first[1];p=w.p[1];n=w.tables.one[:,0]
    q=lower(h+np.maximum(0,later),p,.1)-np.maximum(v,0)
    return dict(plan=apply(q),myopic=apply(n),adv=apply(n-np.maximum(v,0)),
                static=apply(n,False),fixed=apply(q,False))

def test(ds):
    b=source(ds)[0];t=table50(ds)[0]
    for s in [1200,1201,1202,1203]:
        w=inputs48(ds,s);old=route(ds,w,K)['plan']
        if s==1200:out={}
        for tag in ['street','local','city']:
            m=policy52(ds,w,*update52(ds,w,tag))
            h=t[m['plan'],b.i]
            out.setdefault(tag,[]).append(np.r_[sum(old!=m['plan']),(h-t[old,b.i]).sum(0),
                 [(h-t[m[x],b.i]).sum() for x in ('myopic','adv','static','fixed')]])
    for tag,a in out.items():print(ds,tag,np.mean(a,0).round(1),flush=True)
if __name__=='__main__':
    for ds in sets:test(ds)
