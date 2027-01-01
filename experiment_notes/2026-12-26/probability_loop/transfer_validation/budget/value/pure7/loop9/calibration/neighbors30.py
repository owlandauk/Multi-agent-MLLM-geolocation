from distant29 import *
from sphere import embed
from scipy.spatial import cKDTree
def neighbors30(b,s):
    coords=embed(np.where(s.ok[:,:,None],b.P,np.nan))
    valid=s.ok[:,6]&s.spec[:,6]&(s.cc[:,6]>0)
    # Unique city-country pairs, excluding any supported by this image alone.
    samples=np.column_stack([coords[valid,6],s.cc[valid,6]])
    points,inv,freq=np.unique(samples,axis=0,return_inverse=True,return_counts=True)
    identity=np.full(len(s.i),-1)
    identity[valid]=inv
    query=np.nan_to_num(coords)
    tree=cKDTree(points[:,:3])
    d,idx=tree.query(query,k=7)
    active=(idx!=identity[:,None,None])|(freq[idx]>1)
    matches=s.cc[:,:,None]==points[:,3][idx]
    mask=s.ok&(s.cc>0)
    d1=(np.where(active&matches,d,np.inf).min(2)*6371)
    d2=(np.where(active&~matches,d,np.inf).min(2)*6371)
    incompatible=mask&(d2<100)&(d1>200)
    compatible=mask&(d1<100)&(d2>200)
    return incompatible,compatible,d1,d2
def scan(b,s,k,names):
    i,D,a=s.i,s.D,s.a
    valid=layers(s)[4]
    no,yes,d1,d2=neighbors30(b,s)
    finish,m,f,mat,z,old=terms(s)
    out={}
    for tag,bad in [('no',no),('strict',no&(d2<25)),('wide',(d1>200)&(d2<200)),('rare',(d1>750)&(s.cc>0))]:
        delta=(mat*bad[:,None]).sum(2)
        r=finish(f-delta,m-.5*delta)
        best=np.where(valid&~bad,m+f,-1e8).argmax(1)
        for key,j in [('mode',best),('medoid',a),('remove',r),('g',i*0+6)]:
            use=bad[i,k]&valid[i,j]&~bad[i,j]
            gap=D[i,j,k]
            for label,x in [('all',i>=0),('yes',yes[i,j]),('rare',gap>2500),('near',gap<=2500),('raw',k<6)]:
                out[tag,key,label]=np.where(use&x,j,k)
    return out
if __name__=='__main__':
    y=run29(scan)
    show29(y)
    for ds in DEV:
        src=cohort7(ds)
        b,s,k,t,m=current24(ds)
        k=distinct28(s,np.where(k>=14,k-14,k),geoinfo(ds).named)
        no,yes,d1,d2=neighbors30(src,s)
        print(ds,no.sum(0),np.bincount(k[no[s.i,k]],minlength=14))
