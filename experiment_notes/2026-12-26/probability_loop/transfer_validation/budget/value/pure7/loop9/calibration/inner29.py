from distant29 import *
def finer(b,s,k,names):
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
    regional=mass(750);global_=mass(2500);fine=mass(25)
    safe=~((D[i,k,None]<=2500)&(D>2500)&valid[:,None]).any(2)
    out={}
    for tag,x in [('fine',unique),('middle',regional+unique),('mixed',fine+unique),('compact',fine),('joint',fine+unique+regional+global_)]:
        fresh=x-x[i,k,None]
        for label,validity in [('same',same),('all',True),('more',fine>=fine[i,k,None]),('country',s.H>=s.H[i,k,None]),('direct',k[:,None]<6),('coarse',~s.spec[:,7,None])]:
            guard=domain&(diag>25)&(diag<=200)&~protect[:,None]&validity&(fresh>=.99)&(votes>=2)&(extra>=0)&safe
            for key,gate in [('rare',delta>0),('common',delta<0),('different',diff.any(2)),('extra',unique>unique[i,k,None])]:
                rule=guard&gate
                j=np.where(rule,fresh+.25*delta,-1e8).argmax(1)
                out[tag,label,key]=np.where(rule[i,j],j,k)
    return out
if __name__=='__main__':show29(run29(finer))
