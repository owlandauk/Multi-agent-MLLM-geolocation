from neighborhood import *
from duplicate17 import bygroup
def corrections(b,s,k,inputs):
    # The direct outputs each supply a numeric and a lexical position.
    info,g,h=inputs
    i,D,a=s.i,s.D,s.a
    ok=layers(s)[4]
    loc=g[i,k]
    p=np.where(ok[:,:,None],b.P,np.nan)
    dist=geo(loc[:,None],p)
    diff=dist[i,k]
    x=D[i,k]
    support=lambda r:((dist<=r)&ok).sum(1)-((x<=r)&ok).sum(1)
    delta=geo(g[:,:6],loc[:,None])
    word=info.named
    match=(word[:,:6]==word[i,k,None])&ok[:,:6]
    same=match.sum(1)
    other=ok.copy()
    other[i,k]=False
    d1=np.where(other,dist,np.inf)
    d2=np.where(other,x,np.inf)
    out={}
    for name,scope in [('mid',(diff>200)&(diff<=750)),('far',diff>750),('near',(diff>25)&(diff<=200))]:
        for label,rule in [('all',i>=0),('agree',same>1),('weak',same==1),('v',~s.spec[:,7]),('better',support(200)>=0),('gain',support(200)>0),('closer',np.nanmin(d1,1)<np.min(d2,1)),('valid',np.any(d1<=200,1)),('broad',support(750)>=0),('def',match[:,0])]:
            out[name,label]=scope&rule&(k<6)&(word[i,k]!='')
    return out,loc
def study(ds):
    b,s,k=input21(ds)
    x=lookup15(ds,b)
    old=scoring(ds).hit[s.i,refine(b,s,k,x)]
    masks,loc=corrections(b,s,k,x)
    change=(geo(loc,b.gt)[:,None]<=RADII)-old
    return {key:bygroup(ds,m[:,None]*change) for key,m in masks.items()}
if __name__=='__main__':
    data=[study(ds) for ds in DEV]
    for k in data[0]:
        a=np.vstack([d[k].sum(0) for d in data])
        if a.sum(1).min()>=-2 or k[1]=='all':print(k,a.ravel())
