from locked11 import *
F12=DATA/'locked12'
def ver12():
    return hashlib.sha256(ver11().encode()+Path(__file__).read_bytes()).hexdigest()
def route12(b,p,u,sl=True,dst=True):
    _,today,n=route11(b,p,u,sl,dst)
    skip=n[:,0]
    later=skip[:,None]*np.array([1.,1.,.25,.5,.5,1.,1.,1.])
    # Reserve more of the subsequent name budget when V is often informative.
    price=.5+.25*selector(b,p)['agree']
    cont=(p*np.maximum(later-price[:,None],0)).sum(1)-np.maximum(skip-price,0)
    return today+.2*cont,today,n
def arms12(name):
    b=cohort7(name)
    p,u,_=forecast(name);post=updated(b,p)
    fixed,dynamic=arms11(name)
    for s,d in product([0,1],repeat=2):
        tag=str(s)+str(d)
        q,now,n=route12(b,post,u,s,d)
        dynamic[tag+'1']=q,n,dynamic[tag+'1'][2]
        if s*d:dynamic['onlyplan']=q,n,fixed['C11'][1]
    return fixed,dynamic
def run12(name):
    b=cohort7(name)
    p,u,_=forecast(name);post=updated(b,p)
    if not selector(b,post)['agree'].any():
        with np.load(F10/name/'arms.npz') as z:
            assert str(z['model'])==ver10()
            for s,d in product([0,1],repeat=2):
                q,_,n=route12(b,post,u,s,d)
                tag=str(s)+str(d)
                assert np.array_equal(q,z['q'+tag+'1']) and np.array_equal(n,z['n'+tag+'1'])
        (F12/name).mkdir(exist_ok=True,parents=True)
        for file in ['boot','arms']:
            with np.load(F10/name/(file+'.npz')) as z:
                pack=dict(z);pack['model']=ver12();np.savez_compressed(F12/name/(file+'.npz'),**pack)
    else:
        export9(name,F12,arms12,ver12())
    results9(name,F12)
if __name__=='__main__':
    print(ver12(),flush=True)
    for name in sys.argv[1:]:run12(name)
