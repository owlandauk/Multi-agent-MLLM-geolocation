from locked28 import *
from rare28 import votes28
from duplicate17 import quality
from headroom25 import current24
from batches26 import batches
def run29(fn):
    data=[]
    for ds in DEV:
        src=cohort7(ds)
        b,s,k,_,_=current24(ds)
        names=geoinfo(ds).named
        k=distinct28(s,np.where(k>=14,k-14,k),names)
        data.append(quality(ds,fn(src,s,k,names),src,s,k))
    return {key:np.concatenate([r[key] for r in data]) for key in data[0]}
def stress29(fn):
    data=[]
    for b,idx,inputs,base,t,p,u in batches():
        q,_,n=route22(b,p,u);m=routes(b,q,n);i=b.i
        s=visible(b,m>=2,m%2==1)
        names=geoinfo('original').named[idx]
        k=distinct28(s,base[m,i],names)
        candidates=fn(b,s,k,names)
        h=np.concatenate([b.hit,(geo(inputs[1][:,:6],b.gt[:,None])[:,:,None]<=RADII)],1)
        snap=np.tile(np.arange(14),(len(i),1))
        for col in range(6):snap[:,col]=refine(b,s,i*0+col,inputs)
        old=h[i,snap[i,k]]
        data.append({key:(h[i,snap[i,j]]-old).sum(0) for key,j in candidates.items()})
    return {key:np.stack([r[key] for r in data]) for key in data[0]}
def show29(y):
    def score(v):
        main=np.vstack([v[:2],v[2:].sum(0)])
        r=main[:,2]+main[:,4]
        return (int((main.sum(1)>=-1).all()),int((r>=0).all()),int((main[:,2]>=-1).all()),
                int((main[:,4]>=-1).all()),r.sum(),main.sum())
    for k,v in sorted(y.items(),key=lambda z:score(z[1]),reverse=True)[:6]:print(k,v[:2].sum(1),v[2:].sum(0))
    for k,v in sorted(y.items(),key=lambda z:-z[1][2:,[2,4]].sum())[:4]:print(k,v[:2].sum(1),v[2:].sum(0))
def further(b,s,k,names):
    i,D,a=s.i,s.D,s.a
    valid,w,freq,rep,rarity,diff,unique=votes28(s,names)
    diag=D[i,k]
    domain=(w!=w[i,k,None])&valid&(w!='')&(s.cc!=0)
    same=s.cc==s.cc[i,k,None]
    delta=rarity-rarity[i,k,None]
    votes=(D[:,:,:6]<=200).sum(2)
    extra=(D[:,:,:6]<=750).sum(2)-(D[i,k,:6]<=750).sum(1,keepdims=True)
    protect=s.spec[:,7]&(D[i,k,7]<200)
    def mass(r):return ((D<=r)@(1./rep.clip(1)*(w!=''))[:,:,None])[:,:,0]
    regional=mass(750);global_=mass(2500)
    advance=global_-global_[i,k,None]
    broad=((D<=2500)&valid[:,None]).sum(2)
    net=broad-broad[i,k,None]
    out={}
    for tier,scope in [('middle',(diag>750)&(diag<=2500)&(net>=0)),('far',diag>2500)]:
        for tag,x in [('fine',unique),('middle',regional),('far',global_)]:
            fresh=x-x[i,k,None]
            for label,validity in [('same',same),('all',True),('more',advance>=.99),('country',s.H>=s.H[i,k,None]),('coarse',~s.spec[:,7,None])]:
                guard=domain&scope&~protect[:,None]&validity&(fresh>=.99)&(votes>=2)&(extra>=0)
                for key,gate in [('rare',delta>0),('common',net>=0),('different',diff.any(2))]:
                    rule=guard&gate
                    j=np.where(rule,fresh+delta,-1e8).argmax(1)
                    out[tier,tag,label,key]=np.where(rule[i,j],j,k)
    return out
if __name__=='__main__':show29(run29(further))
