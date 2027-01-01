from retrieve31 import *
def transfer31(b,s,k,names):
    i,D,a=s.i,s.D,s.a
    ok=layers(s)[4]
    protect=s.spec[:,7]&(D[i,k,7]<200)
    safe=~((D[i,k,None]<=2500)&(D>2500)&ok[:,None]).any(2)
    sup=support31(b,s,names)
    delta=sup-sup[i,k,None]
    x,y,z=np.moveaxis(delta,2,0)
    gap=D[i,k]
    band=(gap>200)&(gap<=2500)&safe&ok&~protect[:,None]
    coarse=(D[:,:,:6]<750).sum(2)
    local=(D[:,:,:6]<200).sum(2)
    out={}
    for tag,valid in [('all',(x>=0)&(y>=0)),('some',x+y>=0),('near',x>=0),('mixed',x+y>0),('wide',y>=0),
                       ('support',coarse>=coarse[i,k,None]),('direct',local>=local[i,k,None]),('short',gap<=750)]:
        for label,use in [('all',i>=0),('raw',k<6),('g',k==6),('weak',~s.spec[:,7])]:
            for cut in [.1,.25]:
                gate=band&valid&use[:,None]&(z>cut)
                rank=np.where(gate,x+y+z,-1e9)
                j=rank.argmax(1)
                out[tag,label,cut]=np.where(gate[i,j],j,k)
    return out
if __name__=='__main__':show29(run29(transfer31))
