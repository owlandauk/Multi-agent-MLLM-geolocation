from locked24 import *
from value22 import table21
from collections import Counter
@lru_cache(maxsize=6)
def current24(ds):
    src=cohort7(ds)
    b=scoring(ds)
    if ds=='original':
        p,u,_=forecast(ds)
        q,_,n=route22(src,updated(src,p),u)
        t=table21(ds)
    else:
        with np.load(F24/ds/'arms.npz') as z:
            assert str(z['model'])==ver24()
            q,n,t=z['q111'],z['n111'],z['t111']
    m=routes(src,q,n)
    k=t[m,b.i]
    return b,visible(src,m>=2,m%2==1),k,t,m
def room(ds):
    b,s,k,t,m=current24(ds)
    i=b.i; h=b.hit[i,k,2]
    ok=layers(s)[4]
    paid=(b.hit[:,:14,2]*ok).max(1)
    old=(b.hit[i,t,2]).max(0)
    print(ds,len(i)-h.sum(),'paid correction',((paid>h)).sum(),'alt order',((old>h)).sum(),'only alt',((paid<=h)&(old>h)).sum())
    raw=np.where(k>=14,k-14,k)
    label=np.where(s.v,geoinfo(ds).kind,'skip')
    print(Counter(label.tolist()).most_common(10))
    for j in [6,7]:
        g=s.ok[:,j]&~s.spec[:,j]
        print(j,g.sum(),int((g&(h==0)&(b.hit[:,j,2]==1)).sum()),int((g&(paid==0)&(b.hit[:,j,2]==1)).sum()))
if __name__=='__main__':
    for ds in [*DEV,'disjoint']:room(ds)
