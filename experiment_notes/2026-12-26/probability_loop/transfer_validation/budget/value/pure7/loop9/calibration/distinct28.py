from local28 import *
def distinct28(b,s,k,inputs,info):
    i,D,a=s.i,s.D,s.a
    valid,w,freq,rep,rarity,diff,unique=votes28(s,info.named)
    diag=D[i,k,:6]
    scope=(diag>200)&(diag<=750)&valid[:,:6]&(w[:,:6]!='')
    same=(w[:,:6]!=w[i,k,None])&(s.cc[:,:6]==s.cc[i,k,None])&(s.cc[:, :6]!=0)
    delta=rarity[:,:6]-rarity[i,k,None]
    fresh=unique[:,:6]-unique[i,k,None]
    small=(D[:,:6,:6]<=200).sum(2)
    extra=(D[:,:6,:6]<=750).sum(2)-(D[i,k,:6]<=750).sum(1,keepdims=True)
    wider=~((D[i,k,None]<=2500)&(D[:,:6]>2500)&valid[:,None]).any(2)
    protect=s.spec[:,7]&(D[i,k,7]<200)
    out={}
    for tag,flag in [('more',fresh>=.99),('distinct',diff[:,:6].any(2)),('repeat',rep[:,:6]>=2),('relative',small>(D[i,k,:6]<=200).sum(1,keepdims=True))]:
        for label,gate in [('V',~protect),('raw',k<6),('weak',~s.spec[:,7]),('mild',k!=7),('repeat',rep[i,k]>=2),('notG',k!=6),('g',k==6)]:
            guard=scope&flag&gate[:,None]&same&(fresh>1.e-6)&(delta>0)&(small>=2)
            for key,allowed in [('all',guard),('safe',guard&wider),('retain',guard&wider&(extra>=0))]:
                j=np.where(allowed,fresh+delta,-1e8).argmax(1)
                out[tag,label,key]=np.where(allowed[i,j],j,k)
    return out
if __name__=='__main__':
    y=screen28(distinct28)
    for k,v in sorted(y.items(),key=lambda z:-z[1][:,2].sum())[:6]:print(k,v[:2].sum(0),v[2:].sum(0))
