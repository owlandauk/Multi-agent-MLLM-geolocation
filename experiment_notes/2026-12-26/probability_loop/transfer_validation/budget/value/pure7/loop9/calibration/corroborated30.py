from neighbors30 import *
def recovered(b,s,k,names):
    i,D,a=s.i,s.D,s.a
    valid,w,freq,rep,rarity,diff,unique=votes28(s,names)
    no,yes,d1,d2=neighbors30(b,s)
    old=D[i,k]
    same=s.cc==s.cc[i,k,None]
    scope=(old>200)&(old<=2500)&(w!=w[i,k,None])&valid&yes
    protect=~(s.spec[:,7]&(old[:,7]<=200))
    safe=~((old[:,None]<=2500)&(D>2500)&valid[:,None]).any(2)
    extra=(D[:,:,:6]<=750).sum(2)-(old[:,:6]<=750).sum(1,keepdims=True)
    broad=(D[:,:,:6]<=200).sum(2)
    fresh=unique-unique[i,k,None]
    delta=rarity-rarity[i,k,None]
    out={}
    for tag,flag in [('close',d1<=10),('rare',delta>1.),('direct',k[:,None]<6),('weak',~s.spec[:,7,None]),('different',fresh>0)]:
        for label,validity in [('distinct',fresh>.9),('same',same),('raw',k[:,None]<6),('multiple',broad>=2),('better',d1<d1[i,k,None])]:
            rule=scope&flag&protect[:,None]&validity&safe&(extra>=0)&(delta>0)
            for key,score in [('diverse',fresh+delta),('close',-d1+fresh),('numerous',broad+fresh)]:
                j=np.where(rule,score,-1e8).argmax(1)
                out[tag,label,key]=np.where(rule[i,j],j,k)
    return out
if __name__=='__main__':show29(run29(recovered))
