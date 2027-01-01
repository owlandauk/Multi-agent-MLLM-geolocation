from inspect13 import *
from copy import deepcopy
def counter(b,s,gone):
    x=deepcopy(s)
    for pos in gone:
        x.D[:,pos,:]=1e6;x.D[:,:,pos]=1e6
        x.cc[:,pos]=0;x.text[:,pos]=False;x.H[:,pos]=0
        x.spec[:,pos]=False;x.ok[:,pos]=False
    x.k=x.a.copy()
    if 7 in gone:x.v=np.zeros_like(x.v);x.H[:]=0
    return final(b,x)
def probe(ds):
    b,s,k,t=current(ds)
    i,D,a=s.i,s.D,s.a
    alts={'A':a,'G':6+0*i,'V':7+0*i,'noG':counter(b,s,[6]),'direct':counter(b,s,[6,7]),'reset':counter(b,s,[])}
    out={}
    for variant in ['base','weighted','prior','specific']:
        r=trust(s,True,True,variant)
        for tag,j in alts.items():
            val=r[i,j]-r[i,k]
            gap=D[i,k,j]
            diff=b.hit[i,j]-b.hit[i,k]
            valid=s.ok[i,j]&((j!=7)|s.spec[:,7])
            for mark,z in [('far',gap>2500),('mid',(gap>200)&(gap<=2500))]:
                for cut in [0,.25,.5,1.]:
                    out[(variant,tag,mark,cut)]=diff[valid&z&(val>cut)].sum(0)
    return out
if __name__=='__main__':
    data=[probe(ds) for ds in DEV]
    y={k:np.stack([r[k] for r in data]) for k in data[0]}
    for k,v in sorted(y.items(),key=lambda kv:-kv[1].sum()):
        if v.sum()>=8 and v.sum(1).min()>=-3 or v[2,4]>=12:print(k,v.ravel())
