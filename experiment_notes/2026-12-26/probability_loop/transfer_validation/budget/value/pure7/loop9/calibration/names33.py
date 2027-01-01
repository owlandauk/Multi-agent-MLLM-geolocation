from update33 import *
def info33(s,names):
    i,D,a=s.i,s.D,s.a
    valid,w,freq,rep,rarity,diff,unique=votes28(s,names)
    v=(w!='')
    def mass(r,category):
        ids=np.asarray(category)
        x=(v/rep.clip(1))*ids
        return (((D<=r)@x[:,:,None])[:,:,0])
    def stats(r):
        direct=mass(r,np.arange(14)<6)
        hierarchy=mass(r,(np.arange(14)>=6)&(np.arange(14)<8))
        new=mass(r,np.arange(14)>=9)
        return direct,hierarchy,new
    return valid,w,freq,rep,rarity,diff,unique,stats
def name33(b,s,k,names):
    i,D,a=s.i,s.D,s.a
    valid,w,freq,rep,rarity,diff,unique,stats=info33(s,names)
    dd,gg,nn=stats(200); dr,gr,nr=stats(750);dc,gc,nc=stats(2500)
    gap=D[i,k]
    protect=s.spec[:,7]&(D[i,k,7]<200)
    gate=valid&s.n[:,None]&(w!='')&(w!=w[i,k,None])
    out={}
    for tag,score in [('full',dd+gg+nn+dr+gr+nr+dc+gc+nc),('cross',(dd+gg)*nn+(dr+gr)*nr+(dc+gc)*nc),
                     ('close',dd+gg+nn),('country',dc+gc+nc),('place',rarity+unique)]:
        for tier,scope in [('local',(gap>200)&(gap<=2500)&~protect[:,None]),('far',gap>2500)]:
            for label,validity in [('fresh',(nn>0)&(dd>0)),('many',nn>1),('G',(nn>0)&(gg>0)),('strong',(nr>1)&(dr>0)),('unique',nc>=nc[i,k,None]+1)]:
                ok=gate&scope&validity&(score>score[i,k,None])
                for name,guard in [('all',i>=0),('absent',nr[i,k]==0),('weak',k<6),('g',k==6)]:
                    j=np.where(ok,score,-1e9).argmax(1)
                    out[tag,tier,label,name]=np.where(ok[i,j]&guard,j,k)
    return out
if __name__=='__main__':summary33(assay33(name33))
