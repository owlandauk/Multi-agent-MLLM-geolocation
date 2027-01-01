"""Use an additional named hypothesis from a purchased hierarchy only
when a separate channel also reports it. V22 planner and V21 endpoints.
"""
from locked22 import *
F23=DATA/'locked23'
def ver23():
    return hashlib.sha256(ver22().encode()+Path(__file__).read_bytes()).hexdigest()

def extra23(s,k,named,keys,sl=True,dst=True):
    finish,m,f,mat,z,old=terms(s,sl,dst)
    i,D=s.i,s.D
    words=np.where(s.ok,named,'')
    other=np.where(s.v[:,None],keys[:,1:],'')
    fresh=(other!='')&(other!=words[:,7,None])
    bonus=((words[:,:,None]==other[:,None])&fresh[:,None]).any(2)
    j=finish(f+bonus,m+bonus)
    gap=D[i,k,j]
    use=(gap>200)&(gap<=2500)&(D[i,old,j]>200)
    return np.where(use,j,k)
def terminal23(b,raw,inputs,info,sl,dst):
    result=[]
    for j in range(4):
        if j<2:
            result.append(raw[j])
            continue
        s=visible(b,np.ones(len(b.i),bool),np.full(len(b.i),bool(j%2)))
        k=np.where(raw[j]>=14,raw[j]-14,raw[j])
        result.append(refine(b,s,extra23(s,k,info.named,info.keys,sl,dst),inputs))
    return np.stack(result)
def arms23(name):
    b=cohort7(name)
    inputs=lookup15(name,b)
    info=geoinfo(name)
    fixed={};dynamic={}
    with np.load(F22/name/'arms.npz') as z,np.load(F21/name/'arms.npz') as prev:
        assert str(z['model'])==ver22() and str(prev['model'])==ver21()
        for key in ('five','C11'):fixed[key]=z['q'+key],z['t'+key]
        for s,d in product([0,1],repeat=2):
            tag=str(s)+str(d)
            raw=prev['t'+tag+'1']
            t=terminal23(b,raw,inputs,info,s,d)
            for key in (tag+'1',tag+'0'):
                dynamic[key]=z['q'+key],z['n'+key],t
            if s*d:
                fixed['local']=z['qlocal'],t
                dynamic['simple']=z['qsimple'],z['nsimple'],t
                dynamic['onlyplan']=z['qonlyplan'],z['nonlyplan'],z['tonlyplan']
                dynamic['previous']=prev['q111'],prev['n111'],raw
                dynamic['oldplan']=prev['q111'],prev['n111'],t
                dynamic['oldterm']=z['q111'],z['n111'],raw
    return fixed,dynamic
def run23(ds):
    old=boot.load7
    try:
        boot.load7=scoring
        export15(ds,F23,arms23,ver23())
    finally:boot.load7=old
    with np.load(F21/ds/'boot.npz') as f:y=dict(zip(f['keys'],f['d'].transpose(1,0,2)))
    with np.load(F23/ds/'boot.npz') as f:z=dict(zip(f['keys'],f['d'].transpose(1,0,2)))
    assert np.array_equal(y['111'],z['previous'])
    b=cohort7(ds)
    print(ds,'change',np.rint((z['111'][0]-z['previous'][0])*len(b.i)/100).astype(int))
    results9(ds,F23)
if __name__=='__main__':
    print(ver23(),flush=True)
    for ds in sys.argv[1:]:run23(ds)
