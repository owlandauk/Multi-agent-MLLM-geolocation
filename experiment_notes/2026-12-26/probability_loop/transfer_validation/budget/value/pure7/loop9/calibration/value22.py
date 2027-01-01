from locked21 import *
from duplicate17 import development,bygroup
def table21(ds):
    if ds!='original':
        with np.load(F21/ds/'arms.npz') as data:
            assert str(data['model'])==ver21()
            return data['t111']
    path=DATA/'devtable21.npz'
    if path.exists():
        with np.load(path) as data:
            assert str(data['model'])==ver21()
            return data['t']
    b,s,x,t=development(ds)
    names=geoinfo(ds).named
    t=enhanced(b,branch21(b,bybranch(b,revised(b,t,names),names,1,1),1,1),lookup15(ds,b))
    np.savez_compressed(path,t=t,model=ver21())
    return t
def inspect(ds):
    t=table21(ds)
    b=scoring(ds)
    p,u,_=forecast(ds)
    q,now,n=route12(b,updated(b,p),u)
    m=routes(b,q,n); i=b.i
    hits=b.hit[i,t]
    print(ds,np.bincount(m),flush=True)
    for shift in (1,2):
        adv=hits[(m|shift),i]-hits[(m&~shift),i]
        print('N' if shift==1 else 'V', 'marginal by arm')
        for a in range(4):
            x=adv[m==a]
            print(a,x.sum(0),np.abs(x).sum())
        if shift==1:
            for a in range(8):
                use=(m>=2)&(obs(b)==a)
                print(a,adv[use&(m==3)].sum(),adv[use&(m==2)].sum(),np.abs(adv[use&(m==2)]).sum())
if __name__=='__main__':
    for ds in DEV:inspect(ds)
