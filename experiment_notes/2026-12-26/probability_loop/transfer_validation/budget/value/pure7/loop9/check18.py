from locked18 import *
from locked13 import revise13
from copy import deepcopy

def validate(ds):
    b=cohort7(ds)
    p,u,_=forecast(ds)
    with np.load(F18/ds/'arms.npz') as z:
        assert str(z['model'])==ver18()
        for policy,bit in [('full','1'),('myopic','0')]:
            key='11'+bit
            m=routes(b,z['q'+key],z['n'+key])
            x=deepcopy(b)
            x.gt=x.hit=x.med=x.ref=x.seven=x.q=None
            mask=np.zeros_like(x.spec)
            mask[m<2,7]=True;mask[m%2==0,9:]=True
            x.D[mask[:,None,:]|mask[:,:,None]]=1e6
            x.H[mask]=0;x.H[m<2]=0
            x.co[mask]=0;x.spec[mask]=~x.spec[mask];x.street[m<2]=~x.street[m<2]
            x.text[mask]=~x.text[mask];x.conf[m<2]=999
            x.P[mask]=999
            for j in range(4):x.init[j,(m&j)!=j]=8
            q,n,paid,post=route18(x,p,u,policy=policy)
            assert np.array_equal(m,routes(x,q,n)) and np.all(m[paid]>=2)
            assert (m//2).sum()==x.vlim and (m%2).sum()==x.nlim
            s=visible(x,m>=2,m%2==1)
            t=np.stack([final(x,visible(x,(m>=2)&v,(m%2==1)&w)) for v,w in product([False,True],repeat=2)])
            k=revise13(s,restore(x,t)[m,x.i])
            names=geoinfo(ds).named.copy();names[mask]='concealed'
            j=corroborate17(s,k,names)
            result=refine(x,s,j,lookup15(ds,x))
            assert np.array_equal(result,z['t'+key][m,x.i])
    print(ds,'verified',flush=True)
if __name__=='__main__':
    for name in ALL:validate(name)
