from dep_screen import *
def local(D,a,k,city,specific,street):
    i=np.arange(len(k)); ds=D[i,k]
    ok=D.diagonal(axis1=1,axis2=2)<1e5
    ok[:,9:]=False
    ok[:,6]&=city
    ok[:,7]&=specific
    opts={}
    for name,q in [('v',np.full(len(i),7)),('g',np.full(len(i),6)),('x',np.full(len(i),8)),('a',a),('b',np.zeros(len(i),int))]:
        for r in (1,25,200,750):
            opts[name+str(r)]=np.where(ok[i,q]&(ds[i,q]<=r),q,k)
    for name,radii in [('local',[1.,25.,200.]),('street',[1.]),('city',[25.,200.]),('soft',[1.,25.,200.,750.,2500.])]:
        z=sum(1/(1+(D/r)**2) for r in radii)
        y=z[:,:,6]*city[:,None]+z[:,:,7]*specific[:,None]+z[:,:,8]
        b=z[:,:,:3].sum(2)
        q=z[:,:,3:6].sum(2)
        for tag,val in [('direct',b+q),('cross',b*.5+q+y*.5),('aux',b+q+y*2),('all',b+q+y),('q',q)]:
            for d in [25,200,750]:
                use=ok&(ds<=d)
                best=np.where(use,val,-1e5).argmax(1)
                for j in [0,1]:
                    m=use[i,best]&(val[i,best]-val[i,k]>j)
                    opts[name+tag+str(d)+'_'+str(j)]=np.where(m,best,k)
    return opts

def runref(b):
    h=b.hit;i=b.i
    x=old(b)['gain_inactive']
    k=np.where(x,b.k,b.s)
    masks=local(visible(b.D,b.v,x),b.a,k,b.city,b.v&b.specific,b.v&b.street)
    return {name:(h[i,t]-h[i,k]).sum(0) for name,t in masks.items()}
if __name__=='__main__':
    s=compare(runref)
    def score(k):
        a=s[k].mean(1).sum(1)/[4536,16728,2997]
        return a.min()+a.mean()*.5
    for k in sorted(s,key=score,reverse=True)[:11]+[k for k in s if k[1:].isdigit()]:
        print(k,s[k].mean(1).round(1).tolist())
