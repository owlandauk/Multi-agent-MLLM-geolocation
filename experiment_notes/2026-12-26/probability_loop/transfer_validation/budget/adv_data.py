from cross_eval import *
def prepare(ds,c='345'):
    b=load(ds,c)
    ii=b.i
    stop=b.v*2
    b.out=decisions(b)
    b.startidx=b.out[stop,ii]
    b.endidx=b.out[stop+1,ii]
    b.base=b.hit[ii,b.startidx]
    b.delta=b.hit[ii,b.endidx]-b.base
    b.pivot=scores(b,'pivot')
    b.neutral=scores(b,'neutral')
    return b
def groups(b):
    i,D,a=b.i,b.D,b.a
    x=pick(b,b.pivot,b.pool,b.limit)
    u=pick(b,b.neutral,b.pool,b.limit)
    s=b.startidx
    ds=D[i,s];da=D[i,a]
    ag=da[:,6]
    out={}
    def g(tag,m):
        mask=b.pool&m
        val=b.delta[mask].sum(0)
        out[tag]=np.r_[mask.sum(),x[mask].sum(),u[mask].sum(),val, np.abs(b.delta[mask]).sum()]
    g('all',i>=0);g('p',x);g('u',u)
    g('distinct',x&~u);g('lost',u&~x)
    n=(da[:,:6]<=200).sum(1)
    for name,p in [('tight',ag<=25),('local',(ag>25)&(ag<=200)),('city',(ag>200)&(ag<=500)),('conflict',(ag>500)&(ag<=1500)),('far',(ag>1500)&(ag<=2500)),('remote',ag>2500)]:
        g(name,p)
    for name,m in [('city',b.city),('no',~b.city)]:
        for j in range(1,7):g(name+str(j),m&(n==j))
        for t,z in [('g',ds[:,6]<.01),('v',b.v&(ds[:,7]<.01)),('B',ds[:,0]<.01),('q',ds[:,3:6].min(1)<.01),('s',ds[:,1:3].min(1)<.01)]:
            g(name+t,m&z)
    return out
if __name__=='__main__':
    data=[[groups(prepare(ds,c)) for c in COMB] for ds in [DS[1],DS[0],DS[2]]]
    for k in data[0][0]:
        mat=np.array([[v[k] for v in group] for group in data]).mean(1)
        print(k,mat[0].round(1),'sums',mat[:,3:-1].sum(1).round(1))
