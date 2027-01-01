"""Reconsider regional decisions only if all previously covered wide observations remain covered."""
from locked12 import *
F13=DATA/'locked13'
def ver13():
    return hashlib.sha256(ver12().encode()+Path(__file__).read_bytes()).hexdigest()
def revise13(s,k,sl=True,dst=True):
    i,D,a=s.i,s.D,s.a
    valid=s.ok.copy()
    valid[:,7]&=s.spec[:,7]
    loss=((D[i,k]<=2500)&(D[i,a]>2500)&valid).any(1)
    r=trust(s,dst,sl,'specific')
    gap=D[i,k,a]
    use=(gap>200)&(gap<=2500)&~loss&s.ok[i,a]&(r[i,a]-r[i,k]>.5)
    return np.where(use,a,k)
def revise_table(b,t,sl=True,dst=True):
    return np.stack([revise13(visible(b,np.full(len(b.i),bool(j//2)),np.full(len(b.i),bool(j%2))),t[j],sl,dst)
                     for j in range(4)])
def arms13(name):
    b=cohort7(name)
    fixed={};dynamic={}
    with np.load(F12/name/'arms.npz') as z:
        assert str(z['model'])==ver12()
        for key in ('five','C11'):fixed[key]=z['q'+key],z['t'+key]
        for s,d in product([0,1],repeat=2):
            tag=str(s)+str(d)
            t=revise_table(b,z['t'+tag+'1'],s,d)
            for key in [tag+'1',tag+'0']:
                dynamic[key]=z['q'+key],z['n'+key],t
            if s*d:
                fixed['local']=z['qlocal'],t
                dynamic['simple']=z['qsimple'],z['nsimple'],t
                dynamic['onlyplan']=z['qonlyplan'],z['nonlyplan'],z['tonlyplan']
                dynamic['previous']=z['q111'],z['n111'],z['t111']
    return fixed,dynamic
def check13(ds):
    with np.load(F12/ds/'boot.npz') as f:y=dict(zip(f['keys'],f['d'].transpose(1,0,2)))
    with np.load(F13/ds/'boot.npz') as f:z=dict(zip(f['keys'],f['d'].transpose(1,0,2)))
    assert np.array_equal(y['111'],z['previous'])
    b=cohort7(ds)
    print(ds,'change',np.rint((z['111'][0]-z['previous'][0])*len(b.i)/100).astype(int))
    results9(ds,F13)
if __name__=='__main__':
    print(ver13(),flush=True)
    for ds in sys.argv[1:]:
        export9(ds,F13,arms13,ver13())
        check13(ds)
