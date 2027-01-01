from refine15 import *
def rules(b,s,k,a,g,h):
    i,D=s.i,s.D
    pts=g[i,k]
    named=(a.named[i,k]!='')&(k<6)&s.ok[i,k]
    near=geo(pts,b.P[i,k])
    support=geo(pts[:,None],np.where(s.ok[:,:,None],b.P,np.nan))
    old=D[i,k]
    ok=s.ok.copy();ok[:,7]&=s.spec[:,7]
    loss=lambda r:((old<=r)&(support>r)&ok).any(1)
    cross=geo(pts,h[i,k])<=100
    safe=~loss(750)&~loss(2500)
    tight=safe&~loss(200)
    same=((a.named==a.named[i,k,None])&ok).sum(1)>1
    under=(near<=25);mid=(near>25)&(near<=200)
    features={'all':under|mid,'cross':under&cross|mid,'text':mid,'repeat':under&same|mid,
              'rare':(under&cross)|(mid&~cross),'context':under&(cross|same)|mid}
    return {(key,label):named&mask&guard for key,mask in features.items() for label,guard in [('safe',safe),('exact',tight)]}
def check(name):
    b,s,k,t=current(name)
    g,h=cached(name,b,s);a=geoinfo(name)
    tests=rules(b,s,k,a,g,h)
    old=b.hit[b.i,k]
    truth=(geo(g[b.i,k],b.gt)[:,None]<=RADII)
    return {key:(truth-old)[m].sum(0) for key,m in tests.items()}
if __name__=='__main__':
    data=[check(ds) for ds in DEV]
    for k in data[0]:print(k,np.stack([r[k] for r in data]).ravel())
