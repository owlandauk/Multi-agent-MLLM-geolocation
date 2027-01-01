from blend10 import *
F11=DATA/'locked11'
def ver11():
    h=hashlib.sha256(ver10().encode())
    for module in ['blend10','locked11']:
        h.update(Path(__file__).with_name(module+'.py').read_bytes())
    return h.hexdigest()
def route11(b,p,u,sl=True,dst=True):
    # A specific V outside the shared mode can be valuable, but only
    # treat it as likely if it beats a vague V both globally and locally.
    return ensemble(b,p,u,sl,dst,selector(b,p)['agree'])
def arms11(name):
    b=cohort7(name)
    p,u,_=forecast(name);post=updated(b,p)
    dynamic={};fixed={}
    with np.load(F10/name/'arms.npz') as z:
        assert str(z['model'])==ver10()
        for key in ('local','five','C11'):fixed[key]=z['q'+key],z['t'+key]
        for s,d in product([0,1],repeat=2):
            tag=str(s)+str(d)
            t=z['t'+tag+'1']
            q,now,n=route11(b,post,u,s,d)
            dynamic[tag+'1']=q,n,t
            dynamic[tag+'0']=now,n,t
            if s*d:
                dynamic['simple']=immediate(b,1,1)+first_wave(b)*5,n,t
                dynamic['onlyplan']=q,n,z['tC11']
    return fixed,dynamic
def run11(name):
    b=cohort7(name)
    p,u,_=forecast(name)
    w=selector(b,updated(b,p))['agree']
    print(name,'switch',w.sum(),flush=True)
    if w.sum()==0:
        with np.load(F10/name/'arms.npz') as z:
            assert str(z['model'])==ver10()
            for s,d in product([0,1],repeat=2):
                q,now,n=route11(b,updated(b,p),u,s,d)
                tag=str(s)+str(d)
                assert np.array_equal(q,z['q'+tag+'1']) and np.array_equal(now,z['q'+tag+'0']) and np.array_equal(n,z['n'+tag+'1'])
        (F11/name).mkdir(exist_ok=True,parents=True)
        with np.load(F10/name/'boot.npz') as z:
            np.savez_compressed(F11/name/'boot.npz',**dict(z),version=ver11())
    else:
        export9(name,F11,arms11,ver11())
    results9(name,F11)
if __name__=='__main__':
    print(ver11(),flush=True)
    for name in sys.argv[1:]:run11(name)
