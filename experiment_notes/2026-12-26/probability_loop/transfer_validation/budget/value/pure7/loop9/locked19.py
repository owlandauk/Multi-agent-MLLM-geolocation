"""Between 200 and 2500 km, correct differential propensity to name places.
Do not displace a city corroborated by the purchased hierarchy.
"""
from relative19 import propensity
from locked17 import *
F19=DATA/'locked19'
def ver19():
    h=hashlib.sha256(ver17().encode())
    for module in ['relative19','locked19']:h.update(Path(__file__).with_name(module+'.py').read_bytes())
    return h.hexdigest()
def lexical(s,k,names,sl=True,dst=True):
    text=np.where(s.ok,names,'')
    i,D=s.i,s.D
    finish,m,f,mat,z,old=terms(s,sl,dst)
    w=propensity(s,text,'precise',5)*(text!='')
    delta=(mat*np.expm1(-.5*w[:,None])).sum(2)
    end=finish(f+delta,m+.5*delta)
    protect=s.spec[:,7]&(D[i,k,7]<200)
    gap=D[i,k,end]
    use=(gap>200)&(gap<=2500)&(D[i,old,end]>200)&~protect
    return np.where(use,end,k)
def bybranch(b,t,names,sl,dst):
    return np.stack([lexical(visible(b,np.full(len(b.i),bool(j//2)),np.full(len(b.i),bool(j%2))),t[j],names,sl,dst)
                     for j in range(4)])
def arms19(name):
    b=cohort7(name)
    inputs=lookup15(name,b)
    names=geoinfo(name).named
    dynamic={};fixed={}
    with np.load(F17/name/'arms.npz') as z:
        assert str(z['model'])==ver17()
        for key in ('five','C11'):fixed[key]=z['q'+key],z['t'+key]
        for s,d in product([0,1],repeat=2):
            tag=str(s)+str(d)
            raw=z['t'+tag+'1']
            base=np.where(raw>=14,raw-14,raw)
            t=enhanced(b,bybranch(b,base,names,s,d),inputs)
            for key in [tag+'1',tag+'0']:
                dynamic[key]=z['q'+key],z['n'+key],t
            if s*d:
                fixed['local']=z['qlocal'],t
                dynamic['simple']=z['qsimple'],z['nsimple'],t
                dynamic['onlyplan']=z['qonlyplan'],z['nonlyplan'],z['tonlyplan']
                dynamic['previous']=z['q111'],z['n111'],raw
    return fixed,dynamic
def run19(ds):
    old=boot.load7
    try:
        boot.load7=scoring
        export15(ds,F19,arms19,ver19())
    finally:boot.load7=old
    with np.load(F17/ds/'boot.npz') as f:y=dict(zip(f['keys'],f['d'].transpose(1,0,2)))
    with np.load(F19/ds/'boot.npz') as f:z=dict(zip(f['keys'],f['d'].transpose(1,0,2)))
    assert np.array_equal(y['111'],z['previous'])
    b=cohort7(ds)
    print(ds,'change',np.rint((z['111'][0]-z['previous'][0])*len(b.i)/100).astype(int))
    results9(ds,F19)
if __name__=='__main__':
    print(ver19(),flush=True)
    for ds in sys.argv[1:]:run19(ds)
