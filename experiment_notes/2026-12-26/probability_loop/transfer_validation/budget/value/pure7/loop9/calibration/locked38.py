"""Static capital support in the absence of a precise hierarchy response."""
from locked37 import *
from sphere import embed
from scipy.spatial import cKDTree
WORLD=DATA/'population38.npz'
F38=DATA/'locked38'
def ver38():
    return hashlib.sha256(ver37().encode()+Path(__file__).read_bytes()+WORLD.read_bytes()).hexdigest()
@lru_cache(maxsize=1)
def capitals():
    with np.load(WORLD) as z:
        return cKDTree(embed(z['coords'])),z['capital']
def central38(b,s,g):
    coords=np.where(s.ok[:,:,None],b.P,np.nan)
    shift=geo(coords,g)
    coords=np.where((shift<750)[:,:,None],g,coords)
    tree,flag=capitals()
    d,idx=tree.query(embed(np.nan_to_num(coords)),k=1)
    return flag[idx]&(d*6371<25)&s.ok
def revise38(s,old,cap,sl=True,dst=True):
    i,D=s.i,s.D
    k=np.where(old>=20,old-20,np.where(old>=14,old-14,old))
    finish,m,f,mat,z,oldx=terms(s,sl,dst)
    adj=(mat*np.expm1(.5*(cap*z[4])[:,None])).sum(2)
    j=finish(f+adj,m+.5*adj)
    ok=(D[i,k,j]>200)&(D[i,j,oldx]>200)&~s.spec[:,7]&(old<20)
    return np.where(ok,j,old)
def arms38(ds):
    b=cohort7(ds)
    empty=np.zeros(len(b.i),bool)
    lookup=access37(ds,b,visible(b,empty,empty)).places
    assert np.isnan(lookup[:,7:]).all()
    fixed={};dynamic={}
    with np.load(F37/ds/'arms.npz') as z:
        assert str(z['model'])==ver37()
        for key in ('five','C11'):fixed[key]=z['q'+key],z['t'+key]
        for sl,dst in product([0,1],repeat=2):
            tag=str(sl)+str(dst)
            raw=z['t'+tag+'1']
            t=raw.copy()
            for a in range(4):
                s=visible(b,np.full(len(b.i),bool(a//2)),np.full(len(b.i),bool(a%2)))
                t[a]=revise38(s,raw[a],central38(b,s,lookup),sl,dst)
            for key in (tag+'1',tag+'0'):
                dynamic[key]=z['q'+key],z['n'+key],t
            if sl*dst:
                fixed['local']=z['qlocal'],t
                for key in ('onlyplan','onlynow','onlysimple','simple'):
                    dynamic[key]=z['q'+key],z['n'+key],t if key=='simple' else z['tC11']
                dynamic['previous']=z['q111'],z['n111'],raw
    return fixed,dynamic
def run38(ds):
    old=boot.load7
    try:
        boot.load7=scoring37
        export37(ds,F38,arms38,ver38())
    finally:boot.load7=old
    with np.load(F37/ds/'boot.npz') as f:y=dict(zip(f['keys'],f['d'].transpose(1,0,2)))
    with np.load(F38/ds/'boot.npz') as f:z=dict(zip(f['keys'],f['d'].transpose(1,0,2)))
    assert np.array_equal(y['111'],z['previous'])
    b=cohort7(ds)
    print(ds,'change',np.rint((z['111'][0]-z['previous'][0])*len(b.i)/100).astype(int))
    results9(ds,F38)
if __name__=='__main__':
    print(ver38(),flush=True)
    for ds in sys.argv[1:]:run38(ds)
