"""After acquisition, separate replacement value from spatial agreement."""
from correlated_eval import *
import sys

def audit(name,c):
    b=cohort(name,c)
    q,r=planners(b)
    sel=schedule(b,q[1],r['plan'])
    v=sel>=2
    x=(sel%2)>0
    H=outcomes(b)
    stop=H[0,2*v,b.i,4].astype(int)
    before=H[1,sel,b.i,4].astype(int)
    after=H[0,sel,b.i,4].astype(int)
    proposed=b.hit[:,8,4].astype(int)
    d=b.D[:,8]
    D=b.D.copy()
    D[~v,7,:]=D[~v,:,7]=1e6
    D[:,8,:]=D[:,:,8]=1e6
    s=regional(D,revised(b)[2*v,b.i],b.city,v&b.specific)
    far=x&(d[:,8]<1e5)&(d[b.i,s]>2500)&(d[b.i,s]<1e5)
    agree7=(d[:,:3]<=25).any(1)
    agree8=(d[:,3:6]<=25).any(1)
    same=agree7|agree8
    aux=((d[:,6]<=25)&b.city)|((d[:,7]<=25)&b.specific&v)
    withheld=far&same&~aux
    assert np.all(after[~withheld]==before[~withheld])
    assert np.all(after[withheld]==stop[withheld])
    out=[]
    for m in (withheld,far&same&aux,far&~same,withheld&agree7&~agree8,withheld&agree8&~agree7):
        dx=proposed[m]-stop[m]
        dz=before[m]-stop[m]
        out.append([m.sum(),(dx>0).sum(),(dx<0).sum(),(dz>0).sum(),(dz<0).sum()])
    return out

if __name__=='__main__':
    for name in sys.argv[1:]:
        data=np.mean([audit(name,c) for c in COMB],axis=0)
        print(name,data,flush=True)
