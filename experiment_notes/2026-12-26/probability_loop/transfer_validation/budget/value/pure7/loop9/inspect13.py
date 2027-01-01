from locked12 import *
@lru_cache(maxsize=6)
def current(ds):
    b=cohort7(ds)
    if ds=='original':
        p,u,_=forecast(ds)
        q,now,n=route12(b,updated(b,p),u)
        m=routes(b,q,n);t=restore(b,table(ds))
    else:
        with np.load(F12/ds/'arms.npz') as z:
            assert str(z['model'])==ver12()
            m=routes(b,z['q111'],z['n111'])
            t=z['t111']
    s=visible(b,m>=2,m%2==1)
    return b,s,t[m,b.i],t
def details(ds):
    b,s,k,t=current(ds)
    a=geoinfo(ds);i=b.i
    same=(a.named==a.named[:,7,None])&s.ok&(a.named!='')
    from collections import Counter
    print(ds,len(k))
    print(Counter(a.kind[s.v]).most_common(6))
    for label,m in [('direct',(k<6)),('fallback',(a.kind=='continent_fallback')&s.v),('G',k==6),('V',k==7),('N',k>=9),('bare',(a.kind=='street_bare')&s.v),('agree',s.v&same[:,:7].any(1)),('nocity',~s.text[i,k])]:
        print(label,m.sum(),(b.hit[i,k]-b.med)[m].sum(0))
if __name__=='__main__':
    for name in ['original','disjoint','remaining']:details(name)
