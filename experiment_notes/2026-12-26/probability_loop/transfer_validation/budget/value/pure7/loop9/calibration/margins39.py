from locked39 import *
def margins(ds='disjoint'):
    b=cohort7(ds)
    with np.load(F39/ds/'boot.npz') as f:z=dict(zip(f['keys'],f['d'].transpose(1,0,2)))
    x=(z['111']-np.maximum(0,z['five']))[1:]
    print('failure frequency',np.mean(x<=1e-9,axis=0))
    print('without each',np.array([(np.delete(x,j,1)>1.e-9).all(1).mean() for j in range(5)]))
    print('only failure',np.mean((x<=1.e-9)&((x<=1.e-9).sum(1)==1)[:,None],0))
    for j in [0,5,10,15]:
        for k in range(0,51):
            if ((x+np.array([0,0,k,0,j])*100/len(b.i))>1.e-9).all(1).mean()>.8:
                print('uniform shift sensitivity, 2500/200',j,k);break
    with np.load(F39/ds/'arms.npz') as z:
        def mask(tag):return routes(b,z['q'+tag],z['n'+tag])
        m=mask('111')
        print('budget',len(m),b.vlim,b.nlim)
        for tag in ['110','simple','previous']:
            alt=mask(tag)
            print(tag,'V and N changed',(m//2!=alt//2).sum(),(m%2!=alt%2).sum(),'endpoints changed',(z['t111'][m,b.i]!=z['t'+tag][alt,b.i]).sum())
if __name__=='__main__':margins()
