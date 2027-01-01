from locked10 import *
from scipy.special import expit
def selector(b,p):
    z=obs(b)[first_wave(b)]
    observed=np.bincount(z,minlength=8)/len(z)
    def mass(x):
        return x[...,3:].sum(-1)-x[...,:2].sum(-1)
    return {'mix':.5,'bank':float(mass(observed)>0),'ex':float((z>=3).mean()),
            'post':1.*(mass(p)>0),'majority':1.*(p[:,3:].sum(1)>.5),
            'soft':p[:,3:].sum(1),'shrink':expit(mass(p)*4),
            'agree':1.*((mass(p)>0)&(mass(observed)>0)),
            'evidence':np.maximum(0,mass(p)),'novel':1.*(p[:,3:].sum(1)>p[:,2]),
            'ratio':p[:,3:].sum(1)/(1-p[:,2]).clip(1.e-6)}
def ensemble(b,p,u,sl,dst,weight):
    x=info_plan(b,p,u,sl,dst,'gini',.25)
    y=info_plan(b,p,u,sl,dst,'new',1.)
    assert np.array_equal(x[2],y[2])
    return x[0]+weight*(y[0]-x[0]),x[1]+weight*(y[1]-x[1]),x[2]

def scan11(ds):
    b=cohort7(ds)
    p,u,_=forecast(ds);post=updated(b,p)
    i=b.i;reference=decide(visible(b))
    out={}
    for s,d in product([0,1],repeat=2):
        t=restore(b,table(ds,s,d),s,d)
        tag=str(s)+str(d)
        for key,w in selector(b,post).items():
            q,now,n=ensemble(b,post,u,s,d,w)
            for label,h in [('1',q),('0',now)]:
                out.setdefault(key,{})[tag+label]=score(b,simulate(b,t,h,n),reference)
    return out
if __name__=='__main__':
    data=[scan11(ds) for ds in DEV]
    for key in data[0]:
        eff=np.stack([effects(d[key]) for d in data])
        full=np.stack([d[key]['111'] for d in data])
        print(key,full.sum(1),eff.ravel())
