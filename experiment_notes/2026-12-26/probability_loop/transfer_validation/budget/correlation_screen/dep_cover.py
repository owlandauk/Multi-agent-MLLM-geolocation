"""Cross-family supported coarse correction with a fine-scale safeguard."""
import numpy as np
def candidates(D,k,city,specific):
    i=np.arange(len(k))
    valid=D.diagonal(axis1=1,axis2=2)<1e5
    ds=D[i,k]
    ok=valid.copy()
    ok[:,9:]=False
    ok[:,6]&=city
    ok[:,7]&=specific
    ok&=(ds>200)&(ds<1e5)
    agree=D<=2500
    ok&=agree[:,:,:3].any(2)&agree[:,:,3:6].any(2)
    def votes(r):
        # Counts of direct coordinates and finite semantic evidence.
        m=D<=r
        return m[:,:,:3].sum(2),m[:,:,3:6].sum(2),m[:,:,6]*city[:,None]*1.+m[:,:,7]*specific[:,None]+m[:,:,8]+m[:,:,9:].mean(2)
    b,q,g=votes(2500)
    f,t,h=votes(200)
    y,z,u=votes(750)
    b0,q0,g0=votes(25)
    cov=b+q+.5*g
    fine=f+t+.5*h
    mid=y+z+.5*u
    local=b0+q0+.5*g0
    def gap(val):
        return val-val[i,k,None]
    val=cov+.1*(fine+mid)
    out={}
    base=gap(val)>1
    for name,m in [
        ('no',base),('local',gap(local)>=0),('near',gap(fine)>=0),('mid',gap(mid)>=0),
        ('small',gap(t)>=0),('other',gap(z)>=0),('cross',t*f>0),('pair',t+f>=2),('tight',t+f>=3),
        ('named',gap(h)>=0),('dense',gap(fine+mid)>=0),('cover',gap(q)>=0),('new',gap(q)>0),
        ('any',gap(t+z)>=0),('direct',gap(f+t)>=0),('geo',gap(g)>=0),('semantic',gap(g+h+u)>=0),
        ('stable',gap(cov+fine+mid)>=0),('nested',gap(fine+mid+local)>=0),
        ('mix',gap(cov*.5+fine+mid+local)>0),
        ('dist',gap(b)>=0),('close',ds<=2500),('separate',ds>2500),
        ('wide',gap(q+z)>=0),('nofall',gap(z+t+q)>=0),
        ('smooth',gap(((1/(1+(D[:,:,:6]/750)**2))).sum(2))>=0),
        ('agree',gap((t>0)*1.+(f>0))>=0),('either',gap(b+q)>1),
        ('bridge',(ds<=2500)&(gap(q)>=0)),('without',gap(cov-g*.5)>=0)]:
        for j in [0,1]:
            keep=ok&m&(gap(val)>j)&(gap(cov)>0)
            a=np.where(keep,val,-1e5).argmax(1)
            out[name+str(j)]=np.where(keep[i,a],a,k)
    return out
