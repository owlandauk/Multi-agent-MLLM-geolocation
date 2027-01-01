from archive import *

def observe(b,v=None,n=None):
    if v is None:v=b.v
    if n is None:n=b.paid
    k=b.init[2*v+n,b.i]
    D=b.D.copy()
    D[~v,7,:]=D[~v,:,7]=1.e6
    D[~n,9:,:]=D[~n,:,9:]=1.e6
    ok=D.diagonal(axis1=1,axis2=2)<1e5
    i=b.i
    cc=b.co*ok
    return SimpleNamespace(i=i,D=D,a=b.a,k=k,ok=ok,cc=cc,spec=b.spec&ok,city=b.spec[:,6],
                           street=b.street&v,n=n,v=v)

def delta(b,k):
    return (b.hit[b.i,k]-b.ref).sum(0)

def demo(s):
    D,i,a,k=s.D,s.i,s.a,s.k
    da=D[i,a]
    dk=D[i,k]
    move=D[i,a,k]
    y={'old':k,'anchor':a}
    for l in [200,500,700,750,1000,1500,2000,2500,4000]:
        y['revert'+str(l)]=np.where((move>l)&(move<=2500),a,k)
    broad=(move>750)&(move<=2500)
    for r in (200,750,2500):
        gap=(da[:,:6]<=r).sum(1)-(dk[:,:6]<=r).sum(1)
        for tag,mask in [('all',i>=0),('broad',broad),('near',move<=750)]:
            y[tag+str(r)]=np.where((gap>=2)&mask,a,k)
    for tag,w in [('direct',[1]*6+[0]*8),('equal',[1]*8+[0]+[1]*5),
                  ('greedy',[2]+[1]*5+[2,1,0]+[1]*5),
                  ('family',[1]*6+[2,2,0]+[.5]*5)]:
        def score(r):
            return ((D<=r)*np.array(w)).sum(-1)
        mid,coarse,wide=map(score,[200,750,2500])
        score0=(mid+coarse+wide)
        for e,label in [(score0,'all'),(coarse+wide,'cw'),(wide,'w')]:
            c=e.argmax(1)
            for margin in [1,3]:
                for cutoff in [200,750]:
                    valid=(D[i,c,k]>cutoff)&(e[i,c]-e[i,k]>=margin)
                    y[tag+label+str(margin)+'/'+str(cutoff)]=np.where(valid,c,k)
    return y

def tryit(f=demo,ds=DEV):
    runs=[]
    for name in ds:
        b=read(name)
        runs.append({k:delta(b,p) for k,p in f(observe(b)).items()})
    return {k:np.stack([r[k] for r in runs]) for k in runs[0]}
def disp(y):
    for k,d in y.items():print(k,*[' '.join(map(str,row.tolist()))+' |' for row in d])
if __name__=='__main__':disp(tryit())
