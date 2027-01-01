"""Price disagreements with a high background-guess likelihood.
Extra evidence for far switches must also have higher country support."""
from locked24 import *
from routing27 import prior27,background27,fit27
F27=DATA/'locked27'
def ver27():
    h=hashlib.sha256(ver24().encode())
    for module in ['locked27','routing27','clutter27','rings25','conservative26','batches26','headroom25','locked25']:
        h.update(Path(__file__).with_name(module+'.py').read_bytes())
    return h.hexdigest()
def route27(b,p,u,sl=True,dst=True):
    q,now,n=route22(b,p,u,sl,dst)
    prior=prior27(b,sl,dst)
    penalty=.2*prior['broad']*(1-prior['a'])
    return q-penalty,now-penalty,n
def move27(s,k,bg,sl=True,dst=True):
    i,D=s.i,s.D
    valid=layers(s)[4]
    _,fused=fit27(s,np.exp(-.5*(D/750)**2),bg,.5,sl,dst)
    score=20*fused
    j=np.where(valid,score,-1e9).argmax(1)
    gain=score[i,j]-score[i,k]
    use=(D[i,j,k]>2500)&(k==6)&(s.H[i,j]>s.H[i,k])&(gain>2)
    near=s.spec[:,7]&(D[i,j,7]<=200)
    return np.where(use,np.where(near,7,j),k)
def arms27(ds):
    b=cohort7(ds)
    p,u,_=forecast(ds);post=updated(b,p)
    inputs=lookup15(ds,b)
    fixed={};dynamic={}
    with np.load(F24/ds/'arms.npz') as z:
        assert str(z['model'])==ver24()
        for key in ('five','C11'):fixed[key]=z['q'+key],z['t'+key]
        for sl,dst in product([0,1],repeat=2):
            tag=str(sl)+str(dst)
            raw=z['t'+tag+'1']
            t=raw.copy()
            for a in (2,3):
                s=visible(b,np.ones(len(b.i),bool),np.full(len(b.i),bool(a%2)))
                bg=background27(b,s,750)[:,:,1]
                k=np.where(raw[a]>=14,raw[a]-14,raw[a])
                j=move27(s,k,bg,sl,dst)
                t[a]=refine(b,s,j,inputs)
            q,now,n=route27(b,post,u,sl,dst)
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
def run27(ds):
    old=boot.load7
    try:
        boot.load7=scoring
        export15(ds,F27,arms27,ver27())
    finally:boot.load7=old
    with np.load(F24/ds/'boot.npz') as f:y=dict(zip(f['keys'],f['d'].transpose(1,0,2)))
    with np.load(F27/ds/'boot.npz') as f:z=dict(zip(f['keys'],f['d'].transpose(1,0,2)))
    assert np.array_equal(y['111'],z['previous'])
    b=cohort7(ds)
    print(ds,'change',np.rint((z['111'][0]-z['previous'][0])*len(b.i)/100).astype(int))
    results9(ds,F27)
if __name__=='__main__':
    print(ver27(),flush=True)
    for ds in sys.argv[1:]:run27(ds)
