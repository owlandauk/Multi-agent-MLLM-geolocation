from sky import *
def local(b,s,k):
    finish,m,f,mat,z,old=terms(s)
    i,D=s.i,s.D
    out={}
    w=contrasts(b,s,750)['diffuse']
    adj=(mat*np.expm1(w[:,None])).sum(2)
    j=finish(f+adj,m+.5*adj)
    far=(D[i,j,k]>2500)&(D[i,j,old]>200)
    valid=s.ok.copy();valid[:,7]&=s.spec[:,7]
    near=D[i,k]
    for r in [25,200,750]:
        direct=(near[:,:6]<r).sum(1)
        other=((near[:,6:]<r)&valid[:,6:]).sum(1)
        for tag,protected in [('cross',(direct>=1)&(other>=1)),('direct',direct>=2),('many',direct+other>=3),
                    ('confirmed',s.spec[i,k]&(direct+other>1)),('precise',s.spec[i,k]&s.text[i,k]),('oldV',near[:,7]<=r),
                    ('pair',(direct>=2)&(other>=1)),('name',(other>=2)),('rare',s.text[i,k]&(direct>=2)),
                    ('tight',(direct>=2)|(other>=2)),('specific',s.spec[i,k]&(direct>=2))]:
            out[tag,r]=np.where(far&~protected,j,k)
    return out
if __name__=='__main__':
    y=assay(local)
    for k,v in y.items():
        total=v[2:].sum(0)
        if total.min()>=0 and total.sum()>=10:print(k,v[:2].sum(1),total)
