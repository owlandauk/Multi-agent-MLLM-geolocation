"""Calibrated continuation and guarded displacement of isolated city estimates."""
from locked24 import *
from sphere import distance3,embed
F25=DATA/'locked25'
def ver25():
    h=hashlib.sha256(ver24().encode())
    h.update(Path(__file__).read_bytes())
    h.update((Path(__file__).resolve().parents[2]/'sphere.py').read_bytes())
    return h.hexdigest()
def route25(b,p,u,sl=True,dst=True):
    _,now,n=route22(b,p,u,sl,dst)
    pilot=first_wave(b)
    ans=np.eye(8)[obs(b)[pilot]]
    support=(b.D[b.i,b.a,:6]<200).sum(1)
    group=b.co[b.i,b.a]*3+np.searchsorted([1,4],support)
    observed=np.zeros((group.max()+1,8))
    expected=np.zeros_like(observed)
    np.add.at(observed,group[pilot],ans)
    np.add.at(expected,group[pilot],p[pilot])
    reg=32*(.5*ans.mean(0)+.5/8)
    post=p*((observed+reg)/(expected+reg))[group]
    post/=post.sum(1,keepdims=True)
    # Update only the downstream need for N. Immediate V reward stays fixed.
    skip=n[:,0]
    later=skip[:,None]*np.array([1.,1.,.25,.5,.5,1.,1.,1.])
    price=.5+.25*selector(b,p)['agree']
    c=(~b.spec[pilot,7]).mean()
    width=max(c*(1-c),1.e-6)
    def option(x):
        return (np.maximum(x+width,0)**2-np.maximum(x-width,0)**2)/(4*width)
    cont=(post*option(later-price[:,None])).sum(1)-option(skip-price)
    return now+.2*cont,now,n

def arc25(b,s):
    valid=s.ok.copy();valid[:,7]&=s.spec[:,7]
    pts=embed(np.where(valid[:,:,None],b.P,np.nan))
    st=pts[:,6]
    d=distance3(st[:,None],pts)
    direction=pts-(pts*st[:,None]).sum(2,keepdims=True)*st[:,None]
    direction=np.nan_to_num(direction/np.linalg.norm(direction,axis=2,keepdims=True).clip(1e-10))
    strength=np.exp(-.5*((d-200)/15)**2)*(d>25)
    grad=(strength[:,:,None]*direction).sum(1)
    norm=np.linalg.norm(grad,axis=1)
    angle=20/6371
    aim=st*np.cos(angle)+grad/norm[:,None].clip(1e-10)*np.sin(angle)
    new=distance3(aim[:,None],pts)
    permit=s.spec[:,6]&((d<=25).sum(1)==1)&(strength.max(1)>.25)&(norm>1.e-9)
    for r in (25,200,750,2500):permit&=~((d<=r)&(new>r)&valid).any(1)
    coords=np.rad2deg(np.column_stack([np.arcsin(aim[:,2].clip(-1,1)),np.arctan2(aim[:,1],aim[:,0])]))
    return np.where(permit[:,None],coords,np.nan)

def arcs25(b):
    pos=[]
    for j in range(4):
        s=visible(b,np.full(len(b.i),bool(j//2)),np.full(len(b.i),bool(j%2)))
        pos.append(arc25(b,s))
    return np.stack(pos,1)

def scoring25(ds):
    src=cohort7(ds)
    pos=arcs25(src)
    b=scoring(ds)
    extra=(geo(pos,b.gt[:,None])[:,:,None]<=RADII).astype(np.int8)
    b.hit=np.concatenate([b.hit,extra],1)
    return b
def arms25(ds):
    b=cohort7(ds)
    p,u,_=forecast(ds);post=updated(b,p)
    valid=np.isfinite(arcs25(b)[:,:,0]).T
    fixed={};dynamic={}
    with np.load(F24/ds/'arms.npz') as z:
        assert str(z['model'])==ver24()
        for key in ('five','C11'):fixed[key]=z['q'+key],z['t'+key]
        for sl,dst in product([0,1],repeat=2):
            tag=str(sl)+str(dst)
            raw=z['t'+tag+'1']
            t=np.where((raw==6)&valid,20+np.arange(4)[:,None],raw)
            q,now,n=route25(b,post,u,sl,dst)
            assert np.array_equal(now,z['q'+tag+'0']) and np.array_equal(n,z['n'+tag+'1'])
            dynamic[tag+'1']=q,n,t
            dynamic[tag+'0']=now,n,t
            if sl*dst:
                fixed['local']=z['qlocal'],t
                dynamic['onlyplan']=q,n,z['tC11']
                dynamic['simple']=z['qsimple'],z['nsimple'],t
                dynamic['previous']=z['q111'],z['n111'],raw
                dynamic['oldplan']=z['q111'],z['n111'],t
                dynamic['oldterm']=q,n,raw
    return fixed,dynamic
def export25(ds,folder,arms,model):
    b=cohort7(ds)
    fixed,dynamic=arms(ds)
    pack=dict(fkeys=list(fixed),dkeys=list(dynamic),digest=digest(),model=model)
    for k,(q,t) in fixed.items():pack['q'+k]=q;pack['t'+k]=t
    for k,(q,r,t) in dynamic.items():
        pack['q'+k]=q;pack['n'+k]=r;pack['t'+k]=t
        m=routes(b,q,r)
        assert np.all(m[first_wave(b)]>=2) and (m//2).sum()==b.vlim and (m%2).sum()==b.nlim
        sel=t[m,b.i]
        assert not np.any((sel==8)|((sel==7)&(m<2))|((sel>=9)&(sel<14)&(m%2==0)))
        assert np.all((sel<20)|(sel==20+m))
    (folder/ds).mkdir(exist_ok=True,parents=True)
    np.savez_compressed(folder/ds/'arms.npz',**pack)
    boot.DEST=folder
    boot.run(ds)


def run25(ds):
    old=boot.load7
    try:
        boot.load7=scoring25
        export25(ds,F25,arms25,ver25())
    finally:boot.load7=old
    with np.load(F24/ds/'boot.npz') as f:y=dict(zip(f['keys'],f['d'].transpose(1,0,2)))
    with np.load(F25/ds/'boot.npz') as f:z=dict(zip(f['keys'],f['d'].transpose(1,0,2)))
    assert np.array_equal(y['111'],z['previous'])
    b=cohort7(ds)
    print(ds,'change',np.rint((z['111'][0]-z['previous'][0])*len(b.i)/100).astype(int))
    results9(ds,F25)
if __name__=='__main__':
    print(ver25(),flush=True)
    for ds in sys.argv[1:]:run25(ds)
