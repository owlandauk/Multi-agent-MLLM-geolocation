from dep_route import *

def filters(D,s,k,city,specific):
    i=np.arange(len(s))
    x=D[:,8]
    d=D[i,s,8]
    out={}
    for r in (.01,1.,25.,200.):
        b=(x[:,:3]<=r).any(1)
        q=(x[:,3:6]<=r).any(1)
        geo=((x[:,6]<=r)&city)|((x[:,7]<=r)&specific)
        for t,m in [('Q',q&~(b|geo)),('any',q|b),('B',b&~q),('dup',q|b|geo),
                    ('both',q&b),('coord',(q|b)&~geo),('solo',(q^b)&~geo)]:
            for d0 in (200,750,2500):
                out[str(r)+t+str(d0)]=np.where((d>d0)&m,s,k)
    return out

def study(b):
    h=b.hit;i=b.i
    x=old(b)['consensus']
    mask=visible(b.D,b.v,x)
    k=regional(mask,np.where(x,b.k,b.s),b.city,b.v&b.specific)
    s=regional(visible(b.D,b.v,np.zeros(len(i),bool)),b.s,b.city,b.v&b.specific)
    return {name:(h[i,t]-h[i,k]).sum(0) for name,t in filters(mask,s,k,b.city,b.v&b.specific).items()}

if __name__=='__main__':
    s=compare(study,COMB)
    def score(k):
        a=s[k].mean(1).sum(1)/[4536,16728,2997]
        return a.min()+a.mean()*.5
    show(s,sorted(s,key=score,reverse=True)[:8]+['1.0Q750','1.0B750','1.0both750','1.0any750','25.0Q750','25.0any750'])
