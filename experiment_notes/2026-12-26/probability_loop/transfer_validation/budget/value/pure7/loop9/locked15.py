"""Snap a selected direct prediction to a compatible observed geocode.
All lookup information comes from six direct outputs and one G per image.
Indices 14 through 19 are geocoded versions of direct hypotheses 0 through 5.
"""
from bounded15 import *
from locked13 import ver13,F13
from copy import copy
F15=DATA/'locked15'
def ver15():
    h=hashlib.sha256(ver13().encode())
    for module in ['gaz','geocode15','bounded15','locked15']:
        h.update(Path(__file__).with_name(module+'.py').read_bytes())
    for ds in ALL:
        h.update((DATA/(ds+'_geo15.npz')).read_bytes())
        h.update((DATA/(ds+'_gaz.npz')).read_bytes())
    return h.hexdigest()
def lookup15(ds,b):
    # Mask all optional responses when reading dictionary matches.
    empty=np.zeros(len(b.i),bool)
    g,h=cached(ds,b,visible(b,empty,empty))
    a=geoinfo(ds)
    a=SimpleNamespace(named=a.named.copy())
    a.named[:,6:]=''
    return a,g,h
def refine(b,s,k,inputs):
    permitted=rules(b,s,k,*inputs)['cross','safe']
    return np.where(permitted,14+k,k)
def enhanced(b,t,inputs):
    preds=[]
    for j in range(4):
        s=visible(b,np.full(len(b.i),bool(j//2)),np.full(len(b.i),bool(j%2)))
        preds.append(refine(b,s,t[j],inputs))
    return np.stack(preds)
def arms15(name):
    b=cohort7(name)
    inputs=lookup15(name,b)
    dynamic={};fixed={}
    with np.load(F13/name/'arms.npz') as z:
        assert str(z['model'])==ver13()
        for key in ('five','C11'):fixed[key]=z['q'+key],z['t'+key]
        for s,d in product([0,1],repeat=2):
            tag=str(s)+str(d)
            t=enhanced(b,z['t'+tag+'1'],inputs)
            for key in [tag+'1',tag+'0']:
                dynamic[key]=z['q'+key],z['n'+key],t
            if s*d:
                fixed['local']=z['qlocal'],t
                dynamic['simple']=z['qsimple'],z['nsimple'],t
                dynamic['onlyplan']=z['qonlyplan'],z['nonlyplan'],z['tonlyplan']
                dynamic['previous']=z['q111'],z['n111'],z['t111']
    return fixed,dynamic
def scoring(ds):
    b=copy(cohort7(ds))
    _,g,_=lookup15(ds,b)
    valid=np.isfinite(g[:,:6,0])
    extra=(geo(g[:,:6],b.gt[:,None])[:,:,None]<=RADII).astype(np.int8)
    b.hit=np.concatenate([b.hit[:,:14],extra],1)
    return b
def export15(ds,folder,arms,model):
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
        assert np.all(sel<20)
    (folder/ds).mkdir(exist_ok=True,parents=True)
    np.savez_compressed(folder/ds/'arms.npz',**pack)
    boot.DEST=folder
    boot.run(ds)


def run15(ds):
    old=boot.load7
    try:
        boot.load7=scoring
        export15(ds,F15,arms15,ver15())
    finally:boot.load7=old
    with np.load(F13/ds/'boot.npz') as f:y=dict(zip(f['keys'],f['d'].transpose(1,0,2)))
    with np.load(F15/ds/'boot.npz') as f:z=dict(zip(f['keys'],f['d'].transpose(1,0,2)))
    assert np.array_equal(y['111'],z['previous'])
    b=cohort7(ds)
    print(ds,'change',np.rint((z['111'][0]-z['previous'][0])*len(b.i)/100).astype(int))
    results9(ds,F15)
if __name__=='__main__':
    print(ver15(),flush=True)
    for ds in sys.argv[1:]:run15(ds)
