from inner29 import *
def detail(b,s,k,names):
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
    fine=mass(25)
    safe=~((D[i,k,None]<=2500)&(D>2500)&valid[:,None]).any(2)
    fresh=unique-unique[i,k,None]
    guard=domain&(diag>25)&(diag<=200)&~protect[:,None]&same&(fresh>=.99)&(votes>=2)&(extra>=0)&safe
    j=np.where(guard,fresh+.25*delta,-1e8).argmax(1)
    out={}
    early=(D[i,k,:6]<=25).sum(1)
    later=(D[i,j,:6]<=25).sum(1)
    for tag,use in [('G',k==6),('A',k<6),('medoid',j==a),('new',j>=6),('fresh',rep[i,j]>1),('weak',~s.spec[:,7]),('first',k!=7),('name',k>=9),('known',rep[i,k]>=2)]:
        for label,validity in [('any',i>=0),('no',early==0),('low',early<=1),('gain',later>=early),('keep',fine[i,j]>=fine[i,k]),('strong',fresh[i,j]>=1.99),('support',votes[i,j]>votes[i,k]),('increment',votes[i,j]>=votes[i,k])]:
            rule=guard[i,j]&use&validity
            out[tag,label]=np.where(rule,j,k)
    return out
if __name__=='__main__':
    y=run29(detail);z=stress29(detail)
    for k,v in y.items():
        w=z[k]
        if v[2:,2].sum()>=10 and v[2:,1].sum()>=-5:print(k,v[:2].sum(0),v[2:].sum(0),w.sum(0),int((w[:,2]>0).sum()))
