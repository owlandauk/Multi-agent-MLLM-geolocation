from info10 import *
F10=DATA/'locked10'
def ver10():
    h=hashlib.sha256(manifest().encode())
    for module in ['fusion','decision10','info10','locked10']:
        h.update(Path(__file__).with_name(module+'.py').read_bytes())
    return h.hexdigest()
def arms10(name):
    b=cohort7(name)
    p,u,_=forecast(name);post=updated(b,p)
    dynamic={};fixed={}
    for s,d in product([0,1],repeat=2):
        tag=str(s)+str(d)
        t=restore(b,table(name,s,d),s,d)
        for label,mode,alpha in [('','gini',.25),('alt','new',1.)]:
            q,now,n=info_plan(b,post,u,s,d,mode,alpha)
            dynamic[label+tag+'1']=q,n,t
            dynamic[label+tag+'0']=now,n,t
            if s*d and not label:
                fixed['local']=b.q[3],t
                dynamic['simple']=immediate(b,1,1)+first_wave(b)*5,n,t
                with np.load(NEW/name/'arms.npz') as z:
                    assert str(z['model'])==version()
                    for key in ('five','C11'):fixed[key]=z['q'+key],z['t'+key]
                    dynamic['onlyplan']=q,n,z['tC11']
    return fixed,dynamic
if __name__=='__main__':
    print(ver10(),flush=True)
    for name in sys.argv[1:]:
        export9(name,F10,arms10,ver10())
        results9(name,F10)
