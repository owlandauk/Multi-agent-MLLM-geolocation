from dep_route import *
def posterior(D,s,k,city,specific):
    i=np.arange(len(k))
    x=D[:,8]
    dx=D[i,k,8]
    ds=D[i,s,8]
    step=D[i,s,k]
    out={}
    def setrule(tag,cond):
        out['cancel'+tag]=np.where(cond,s,k)
        out['use'+tag]=np.where(cond&(x[:,8]<1e5),8,k)
    for r in (1,25,200,750,2500):
        b=(x[:,:3]<=r).sum(1)
        q=(x[:,3:6]<=r).sum(1)
        tagged=(x[:,6]<=r)&city | (x[:,7]<=r)&specific
        same=(b>0)|tagged
        both=(q>0)&same
        for key,m in [('same',same&(q==0)),('q',(q>0)&~same),('both',both),
                      ('new',~same&(q==0)),('city',tagged),('two',(b>=2)&(q==0)),('q2',(q>=2)&~same)]:
            for region,mask in [('far',ds>750),('local',ds<=200),('mid',(ds>200)&(ds<=750))]:
                setrule(str(r)+key+region,m&mask)
        # Repeated error: a reroute would sacrifice a majority of Q3 support.
        alt=(D[i,s,3:6]<=r).sum(1)
        new=(D[i,k,3:6]<=r).sum(1)
        for tag,test in [('lost',new<alt),('empty',(new==0)&(alt>0)),('gain',new>alt),('none',q==0)]:
            setrule(str(r)+tag,test&(step>r))
    return out

def study(b):
    h=b.hit;i=b.i
    x=old(b)['consensus']
    mask=visible(b.D,b.v,x)
    k=regional(mask,np.where(x,b.k,b.s),b.city,b.v&b.specific)
    s=regional(visible(b.D,b.v,np.zeros(len(i),bool)),b.s,b.city,b.v&b.specific)
    out=posterior(mask,s,k,b.city,b.v&b.specific)
    return {name:(h[i,t]-h[i,k]).sum(0) for name,t in out.items()}
if __name__=='__main__':
    s=compare(study)
    def score(k):
        a=s[k].mean(1).sum(1)/[4536,16728,2997]
        return a.min()+a.mean()*.5
    for func in [score,lambda k:s[k][0].sum(),lambda k:s[k][1].sum()]:
        show(s,sorted(s,key=func,reverse=True)[:6])
