from names33 import *
def local34(b,s,k,names):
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
    near=(D<=25)@mass[:,:,None]
    count=d+g+v+n
    loose=(D<=750)@mass[:,:,None]
    broad=(D<=2500)@mass[:,:,None]
    gap=D[i,k]
    region=relative(broad[:,:,0])>=-1.e-6
    stable=relative(loose[:,:,0])>=-1.e-6
    same=(s.cc==s.cc[i,k,None])&(s.cc!=0)
    scope=valid&(gap<=2500)&region
    out={}
    for tag,score in [('fam',fam),('count',count),('spec',fam+unique),('plain',unique),('max',unique+d),('cross',d*(g*1.+v+n))]:
        for label,guard in [('g',g),('v',v),('d',d>=2),('n',n>=2),('alt',relative(fam)>0),('more',relative(unique)>=.99),('greedy',D[:,:,0]<=25)]:
            for key,gate in [('city',same&(gap>200)&stable),('close',(gap>25)&(gap<=200)&stable),('local',(gap>200)&(gap<=750)&stable),('country',(gap>200)&same)]:
                ok=scope&guard&gate&(relative(score)>1.e-6)
                j=np.where(ok,score+.1*near[:,:,0],-1e9).argmax(1)
                out[tag,label,key]=np.where(ok[i,j],j,k)
    return out
def report34(y):
    def stats(x):
        return min(x[:3].sum(1).min(),0), min(x[:3,1].min(),0),min(x[:3,4].min(),0),min(x[2,2],x[3:,2].sum())
    for k,v in sorted(y.items(),key=lambda z:stats(z[1]),reverse=True)[:5]:print(k,v[:2].sum(0),v[2],v[3:].sum(0))
    for k,v in sorted(y.items(),key=lambda z:-z[1][2,2])[:5]:print(k,v[:2].sum(0),v[2],v[3:].sum(0))
if __name__=='__main__':report34(assay33(local34))
