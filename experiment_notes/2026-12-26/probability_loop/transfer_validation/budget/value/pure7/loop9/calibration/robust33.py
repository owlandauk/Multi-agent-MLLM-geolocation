from names33 import *
def robust33(b,s,k,names):
    i,D,a=s.i,s.D,s.a
    valid,w,freq,rep,rarity,diff,unique,stats=info33(s,names)
    out={}
    finish,m,f,mat,z,old=terms(s)
    near,mid,far=(sum(stats(r)) for r in (200,750,2500))
    def shared(r):
        dr,hr,nr=stats(r)
        return np.minimum(dr+hr,nr)
    e1,e2,e3=map(shared,(200,750,2500))
    protect=s.spec[:,7]&(D[i,k,7]<200)
    for tag,bonus in [('broad',2*e3),('both',e2+e3),('total',e1+e2+e3),('near',e2),('mixed',.5*e2+1.5*e3)]:
        j=finish(f+bonus,m+.5*bonus)
        gap=D[i,k,j]
        scope=(D[i,j,old]>200)&(gap>200)&s.n
        for label,use in [('regional',gap<=2500),('g',k==6),('raw',k<6),('local',(gap<=2500)&~protect)]:
            for name,gate in [('all',i>=0),('zone',mid[i,j]>=mid[i,k]),('close',near[i,j]>=near[i,k]),('cover',far[i,j]>=far[i,k]),('unseen',e2[i,k]==0),('better',far[i,j]>far[i,k]),('preserve',mid[i,j]+near[i,j]>=mid[i,k]+near[i,k])]:
                out[tag,label,name]=np.where(scope&use&gate,j,k)
    return out
if __name__=='__main__':
    y=assay33(robust33);summary33(y)
    for k,v in y.items():
        if v[2,4]>=6 and v[2,3]>=-2 and v[2,2]>=0 and v[:2].sum(1).min()>=-1:print(k,v[:2].sum(1),v[2],v[3:].sum(0))
