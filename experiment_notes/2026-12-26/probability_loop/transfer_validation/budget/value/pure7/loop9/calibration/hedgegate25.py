from hedge25 import *
def controls(s,idx,dist,d):
    i,D,a=s.i,s.D,s.a
    ok=layers(s)[4]
    step=dist[i[:,None],np.arange(dist.shape[1]),idx[:,None]]
    def loss(r):return (((d[:,None]<=r)&(dist>r))&ok[:,None]).any(2)
    safe=~(loss(200)|loss(750)|loss(2500))
    keep=(dist<=200).sum(2)>(d<=200).sum(1,keepdims=True)
    def score(r,noise):
        return ((.5+.5*np.tanh((r-dist)/noise))*ok[:,None]).sum(2)
    val=score(200,20)+score(750,80)+score(2500,200)
    j=np.where(keep&safe,val-step/1000,-1.e8).argmax(1)
    j=np.where(val[i,j]-val[:,0]>.25,j,0)
    return j
def study(ds):
    b,s,k,_,_=current24(ds);i=s.i
    pts,dist,d,idx=options(b,s,k,lookup15(ds,b))
    j=controls(s,idx,dist,d)
    hit=(distance3(pts[i,j],embed(b.gt))[:,None]<=RADII).astype(int)
    delta=hit-b.hit[i,k]
    names=np.where(s.ok,geoinfo(ds).named,'')
    word=names[i,idx]
    match=(word[:,None]==names[:,:6])&(word[:,None]!='')
    unique=(d<=25).sum(1)
    common=(d<=200).sum(1)
    near=(d[:,:6]<=25).sum(1)
    out={}
    for tag,use in [('sparse',unique==1),('lonely',common==1),('nomatch',~match.any(1)),('nosupport',near==0),('weak',~s.text[i,idx]),('absent',~s.spec[:,7]),('distant',d[:,7]>200),('coarse',~s.spec[:,6]),('low',near<=1),('all',i>=0)]:
        for label,valid in [('direct',idx<6),('g',idx==6),('v',idx==7),('name',idx>=9),('all',i>=0)]:
            active=use&valid&(j>0)
            out[tag,label]=np.r_[active.sum(),delta[active].sum(0)]
    return out
if __name__=='__main__':
    data=[study(ds) for ds in DEV]
    for k in data[0]:
        v=np.stack([r[k] for r in data])
        if v[2,3]>=5 and (v[2,2]+2*v[2,3]>0 or k[1]=='all'): print(k,v[:2].sum(0)[1:],v[-1])
