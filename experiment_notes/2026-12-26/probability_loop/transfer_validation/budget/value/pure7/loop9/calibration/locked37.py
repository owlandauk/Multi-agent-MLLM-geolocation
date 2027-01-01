"""Static GeoNames city correction. Only direct and G outputs are eligible."""
from gazetteer37 import *
F37=DATA/'locked37'
def ver37():
    h=hashlib.sha256(ver35().encode())
    for module in ('gazetteer37','locked37'):
        h.update(Path(__file__).with_name(module+'.py').read_bytes())
    for ds in ALL[:3]:h.update((LEX/(ds+'.npz')).read_bytes())
    return h.hexdigest()
def points37(b,inputs,lookup):
    return np.concatenate([b.P,inputs[1][:,:6],lookup[:,:7]],1)
def scoring37(ds):
    src=cohort7(ds)
    b=copy(src)
    empty=np.zeros(len(b.i),bool)
    lookup=access37(ds,b,visible(b,empty,empty)).places
    points=points37(b,lookup15(ds,b),lookup)
    extra=(geo(points[:,14:],b.gt[:,None])[:,:,None]<=RADII).astype(np.int8)
    b.hit=np.concatenate([b.hit[:,:14],extra],1)
    return b
def correct37(b,s,actual,inputs,lookup):
    i,D=s.i,s.D
    k=np.where(actual>=14,actual-14,actual)
    pos=np.where(s.ok[:,:,None],b.P,np.nan)
    candidate=lookup[i,k]
    raw=pos[i,k].copy()
    snap=actual>=14
    raw[snap]=inputs[1][i[snap],k[snap]]
    shift=geo(raw,candidate)
    valid=layers(s)[4]
    target=geo(candidate[:,None],pos)
    prior=geo(raw[:,None],pos)
    def loss(r):return ((target>r)&(prior<=r)&valid).any(1)
    use=(shift>25)&(((k==6)&(shift<=200))|((k<6)&(shift<=750)))
    return np.where(use&~loss(750)&~loss(2500),20+k,actual)
def arms37(ds):
    b=cohort7(ds)
    inputs=lookup15(ds,b)
    empty=np.zeros(len(b.i),bool)
    lookup=access37(ds,b,visible(b,empty,empty)).places
    assert np.isnan(lookup[:,7:]).all()
    fixed={};dynamic={}
    with np.load(F35/ds/'arms.npz') as z:
        assert str(z['model'])==ver35()
        for key in ('five','C11'):fixed[key]=z['q'+key],z['t'+key]
        for sl,dst in product([0,1],repeat=2):
            tag=str(sl)+str(dst)
            raw=z['t'+tag+'1']
            t=raw.copy()
            for a in range(4):
                s=visible(b,np.full(len(b.i),bool(a//2)),np.full(len(b.i),bool(a%2)))
                t[a]=correct37(b,s,raw[a],inputs,lookup)
            for key in (tag+'1',tag+'0'):
                dynamic[key]=z['q'+key],z['n'+key],t
            if sl*dst:
                fixed['local']=z['qlocal'],t
                for key in ('onlyplan','onlynow','onlysimple','simple'):
                    dynamic[key]=z['q'+key],z['n'+key],t if key=='simple' else z['tC11']
                dynamic['previous']=z['q111'],z['n111'],raw
    return fixed,dynamic
def export37(ds,folder,arms,model):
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
        assert np.all((sel>=0)&(sel<27))
    (folder/ds).mkdir(exist_ok=True,parents=True)
    np.savez_compressed(folder/ds/'arms.npz',**pack)
    boot.DEST=folder
    boot.run(ds)


def run37(ds):
    old=boot.load7
    try:
        boot.load7=scoring37
        export37(ds,F37,arms37,ver37())
    finally:boot.load7=old
    with np.load(F35/ds/'boot.npz') as f:y=dict(zip(f['keys'],f['d'].transpose(1,0,2)))
    with np.load(F37/ds/'boot.npz') as f:z=dict(zip(f['keys'],f['d'].transpose(1,0,2)))
    assert np.array_equal(y['111'],z['previous'])
    b=cohort7(ds)
    print(ds,'change',np.rint((z['111'][0]-z['previous'][0])*len(b.i)/100).astype(int))
    results9(ds,F37)
if __name__=='__main__':
    print(ver37(),flush=True)
    for ds in sys.argv[1:]:run37(ds)
