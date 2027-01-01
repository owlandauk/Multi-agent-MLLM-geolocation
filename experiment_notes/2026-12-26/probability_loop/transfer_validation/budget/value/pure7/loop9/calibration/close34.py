from local34 import *
def close34(b,s,k,names):
    i,D,a=s.i,s.D,s.a
    valid,w,freq,rep,rarity,diff,unique,stats=info33(s,names)
    mass=(w!='')/rep.clip(1)
    def relative(x):return x-x[i,k,None]
    def support(r):
        z=D<=r
        direct=z[:,:,:6].sum(2)
        v=z[:,:,7]&valid[:,7,None]
        g=z[:,:,6]&valid[:,6,None]
        n=(z[:,:,9:]&valid[:,None,9:]).sum(2)
        return direct,g,v,n
    d,g,v,n=support(200)
    fam=(d>=1)*1.+g+v+(n>0)
    near=((D<=25)@mass[:,:,None])[:,:,0]
    count=d+g+v+n
    loose=(D<=750)@mass[:,:,None]
    broad=(D<=2500)@mass[:,:,None]
    gap=D[i,k]
    region=relative(broad[:,:,0])>=-1.e-6
    stable=relative(loose[:,:,0])>=-1.e-6
    same=(s.cc==s.cc[i,k,None])&(s.cc!=0)
    scope=valid&(gap>25)&(gap<=200)&stable&region&(relative(unique)>1e-6)&g
    out={}
    h,l,t,m=support(25)
    precise=(w!='')&(w==w[i,k,None])
    literal=precise[:,6:].any(1)
    for tag,score in [('max',h+near),('raw',unique),('g',l*1.+t),('text',rarity)]:
        for label,guard in [('g',l),('v',t),('d',h>=2),('n',m>=1),('more',relative(near)>=-.01),('strong',relative(h)>=1),('pair',near>=1.99),('spec',relative(fam)>0),('greedy',D[:,:,0]<=25)]:
            for key,gate in [('novote',h[i,k]<=1),('geo',k<6),('direct',k>=6),('nov',~t[i,k]),('weak',~s.text[i,k]),('absent',~literal),('lone',rep[i,k]<=1),('miss',w[i,k]=='')]:
                ok=scope&guard&gate[:,None]
                j=np.where(ok,score+.1*near,-1e9).argmax(1)
                out[tag,label,key]=np.where(ok[i,j],j,k)
    return out
if __name__=='__main__':
    y=assay33(close34)
    report34(y)
    def grade(v):return min(v[2,:3].sum(),v[3:,:3].sum(),v[2,2],v[3:,2].sum())+min(0,v[:2].sum(1).min())
    for k,v in sorted(y.items(),key=lambda z:-grade(z[1]))[:8]:print(k,v[:2].sum(1),v[2],v[3:].sum(0))
