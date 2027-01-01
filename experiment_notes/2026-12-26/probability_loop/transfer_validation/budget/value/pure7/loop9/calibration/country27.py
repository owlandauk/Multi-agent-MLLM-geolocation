"""Estimate the geographic footprint of a country claim from the seven paid outputs."""
from rings25 import *
from sphere import embed
def footprint(b,s):
    xyz=embed(np.where(s.ok[:,:,None],b.P,np.nan))
    c=s.cc
    ok=s.ok[:,:7]&(c[:,:7]>0)
    pts=np.nan_to_num(xyz[:,:7])
    h=np.zeros((c.max()+1,4))
    np.add.at(h,c[:,:7][ok],np.column_stack([np.ones(ok.sum()),pts[ok]]))
    eq=(c[:,:,None]==c[:,None,:7])&ok[:,None]
    cnt=h[c,0]-eq.sum(2)
    vector=h[c,1:]-eq@pts
    length=np.linalg.norm(vector,axis=2)
    center=vector/length[:,:,None].clip(1.e-10)
    spread=np.sqrt(np.clip(2*(1-length/cnt.clip(1)),0,4))*6371
    d=np.nan_to_num(6371*np.arccos(np.clip(center@xyz.swapaxes(1,2),-1,1)),nan=1.e6)
    return spread,d.transpose(0,2,1),cnt
def estimates27(b,s):
    spread,d,count=footprint(b,s)
    D=s.D
    post=s.H[:,None]
    support=(D<=2500)*post
    original=support.max(2)
    same=(s.cc[:,:,None]==s.cc[:,None,:])&(s.cc[:,:,None]>0)
    conf=(count/(count+30))[:,None]
    wide=(spread/(spread+750))[:,None]
    smooth=1/(1+(d/2500)**2)
    modal=(d<2500)
    v=1/(1+(D/2500)**2)
    for name,p in [('same',same),('center',smooth),('union',np.maximum(same,smooth)),('local',v),('hard',modal),('mix',.5*same+.5*v),('intersect',smooth*(D<=2500)),('area',1-wide)]:
        replacement=conf*post*p+(1-conf)*support
        yield name,replacement.max(2)-original
def scan(b,s,k):
    finish,m,f,mat,z,old=terms(s)
    i,D=s.i,s.D
    out={}
    for tag,w in estimates27(b,s):
        for power in [1.,2.,4.]:
            j=finish(f+power*w,m+.5*power*w)
            gap=D[i,j,k]
            use=(D[i,j,old]>200)&(gap>200)
            for label,valid in [('far',gap>2500),('near',(gap<=2500)&~s.spec[:,7]),('mid',(gap<=2500)&~(s.spec[:,7]&(D[i,k,7]<200)))]:
                out[tag,power,label]=np.where(use&valid,j,k)
    return out
if __name__=='__main__':screen25(scan)
