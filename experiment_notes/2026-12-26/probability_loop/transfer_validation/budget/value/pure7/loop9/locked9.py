from factorial9 import *
import bootstrap7 as boot
from report_values import metric

def manifest():
    h=hashlib.sha256(version().encode())
    for module in ['sample','bias','specific','robust9','policy9','dual','value9','locked9']:
        h.update(Path(__file__).with_name(module+'.py').read_bytes())
    return h.hexdigest()
def arms9(name):
    b=cohort7(name)
    p,u,_=forecast(name);post=updated(b,p)
    dynamic={};fixed={}
    for s,d in product([0,1],repeat=2):
        tag=str(s)+str(d)
        t=table(name,s,d)
        q,now,n=utility9(b,post,u,s,d,'novel',.5)
        dynamic[tag+'1']=q,n,t
        dynamic[tag+'0']=now,n,t
        if s*d:
            fixed['local']=b.q[3],t
            dynamic['simple']=immediate(b,1,1)+first_wave(b)*5,n,t
            with np.load(NEW/name/'arms.npz') as z:
                assert str(z['model'])==version()
                for key in ('five','C11'):fixed[key]=z['q'+key],z['t'+key]
                dynamic['onlyplan']=q,n,z['tC11']
    return fixed,dynamic

def export9(ds,folder,arms,model):
    b=cohort7(ds)
    fixed,dynamic=arms(ds)
    pack=dict(fkeys=list(fixed),dkeys=list(dynamic),digest=digest(),model=model)
    for k,(q,t) in fixed.items():pack['q'+k]=q;pack['t'+k]=t
    for k,(q,r,t) in dynamic.items():
        pack['q'+k]=q;pack['n'+k]=r;pack['t'+k]=t
        m=routes(b,q,r)
        assert np.all(m[first_wave(b)]>=2) and (m//2).sum()==b.vlim and (m%2).sum()==b.nlim
        sel=t[m,b.i]
        assert not np.any((sel==8)|((sel==7)&(m<2))|((sel>=9)&(m%2==0)))
    (folder/ds).mkdir(exist_ok=True,parents=True)
    np.savez_compressed(folder/ds/'arms.npz',**pack)
    boot.DEST=folder
    boot.run(ds)

def results9(name,folder=DATA):
    with np.load(folder/name/'boot.npz') as f:z=dict(zip(f['keys'],f['d'].transpose(1,0,2)))
    with np.load(NEW/name/'boot.npz') as f:
        prev=dict(zip(f['keys'],f['d'].transpose(1,0,2)))
        assert all(np.array_equal(z[k],prev[k]) for k in ('five','C11','8'))
    b=cohort7(name)
    def hits(d):
        return np.rint(d[0]*len(b.i)/100).astype(int)
    print(name)
    for k in ['C11','local','111','110','simple','onlyplan']:
        a=z[k]
        d=a-np.maximum(0,z['five'])
        print(k,round((d[1:].min(1)>1.e-9).mean(),5),hits(a-z['C11']),hits(a))
    for k in ['C11','110','simple','local']:
        delta=z['111']-z[k]
        print('vs',k,metric(delta),round((delta[1:].mean(1)>1e-9).mean(),4))
    for m in range(3):
        y=np.mean([z[k[:m]+'1'+k[m:]]-z[k[:m]+'0'+k[m:]] for k in ['00','01','10','11']],0)
        print('factor',m,metric(y))
if __name__=='__main__':
    print(manifest(),flush=True)
    for name in sys.argv[1:]:
        export9(name,DATA,arms9,manifest())
        results9(name)
