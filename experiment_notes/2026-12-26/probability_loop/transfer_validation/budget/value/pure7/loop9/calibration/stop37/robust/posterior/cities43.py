from space43 import *

def votes(r,xy):
    def support(x):
        d=geo(xy[:,None],x)
        return (d<=200).sum(1)
    direct=support(r.x[:,:6])
    g=support(r.x[:,6:7])
    n=support(r.x[:,9:])
    specific=r.s.spec[:,7]
    near=support(r.x[:,7:8])*specific
    anchors=support(r.lex[:,:6])
    return NS(d=direct,g=g,n=n,v=near,a=anchors)

def city_options(r):
    old=votes(r,r.p)
    for j in [0,1]:
        q=r.city[:,j]
        delta=geo(r.p,q)
        t=votes(r,q)
        agree=(t.d+t.g+t.n+t.a)>0
        region=geo(r.x[:,7],q)<=750
        conf=r.w[:,j]
        reliable=r.match[:,j]>.5
        choices=dict(any=r.i>=0,match=reliable,agreement=agree,rare=~agree,regional=region,
                    local=delta<750,cross=delta>2500,near=delta<=2500,
                    two=t.d>=2,one=t.d>=1,more=t.d>old.d,corroborate=(t.g+t.n)>0,
                    unique=(old.d+old.g+old.n)==0,weak=(old.d+old.g+old.n)<=1)
        for tag,group in choices.items():
            for kind,keep in [('all',conf>0),('top',conf>=.5),('strong',conf>=.75)]:
                yield (j,tag,kind),q,group&keep&(delta>200)

def scan(ds):
    r=original(ds);old=hits(ds,r.p)
    res={}
    for key,q,mask in city_options(r):
        res[key]=np.r_[mask.sum(),(hits(ds,q)-old)[mask].sum(0)]
    return res

if __name__=='__main__':
    data=[scan(ds) for ds in sets]
    for k in data[0]:
        z=np.stack([r[k] for r in data])
        if (z[:,1:].sum(1).min()>=-2 and z[:,1:].sum()>8) or z[3,3]>=3 or k[1]=='any':print(k,'m',z[:,0],'net',z[:,1:].sum(1),'200',z[:,3],'dis',z[3,1:])
