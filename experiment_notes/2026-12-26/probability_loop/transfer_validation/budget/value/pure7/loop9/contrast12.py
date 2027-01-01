"""Cross-cohort predictive contrasts with no location labels."""
from locked12 import *
from gaz import geoinfo

def regions(b,s):
    lat,lon=np.moveaxis(np.deg2rad(np.nan_to_num(np.where(s.ok[:,:,None],b.P,np.nan))),-1,0)
    xyz=np.stack([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)],axis=-1)
    return {r:np.rint(xyz*6371/r).astype(np.int64)@np.array([100000000,10000,1]) for r in (50,500,1800)}

def external_prior(name,b,s):
    from collections import Counter
    src=[ds for ds in DEV if ds!=(name if name in DEV[:2] else 'original')]
    other=[cohort7(ds) for ds in src]
    excluded=b.group if name in DEV[:2] else np.load(ref.ROOT/'yfcc26k.npz')['group']
    v=[~np.isin(h.group,excluded) for h in other]
    banks=[regions(x,visible(x)) for x in other]
    keys=regions(b,s)
    for r in keys:
        freq=np.concatenate([f[r][m,:6] for f,m in zip(banks,v)])
        mask=np.concatenate([h.D[m,:6,:6] for h,m in zip(other,v)])
        strong=(mask<750).sum(2)>=4
        valid=np.diagonal(mask,axis1=1,axis2=2)<1e5
        allkeys,inverse=np.unique(np.r_[freq.ravel(),keys[r].ravel()],return_inverse=True)
        a=inverse[:freq.size].reshape(freq.shape);c=inverse[freq.size:].reshape(keys[r].shape)
        def count(g):
            return np.bincount(a[g],minlength=len(allkeys))[c]
        total=count(valid)
        bias=count(strong&valid)-total*strong[valid].mean()
        yield r,bias/(20+total),total

def direct(name):
    b=cohort7(name)
    p,u,_=forecast(name);post=updated(b,p)
    q,now,n=route12(b,post,u)
    mask=routes(b,q,n)
    s=visible(b,mask>=2,mask%2==1)
    k=restore(b,table(name))[mask,b.i]
    return b,s,k
def compare(name):
    b,s,k=direct(name)
    finish,m,f,mat,z,old=terms(s)
    i,D=s.i,s.D
    out={}
    for r,a,total in external_prior(name,b,s):
        for tag,w in [('reliable',a),('contrast',moments(prior9(b,s,r),s,'cohesion')-a),('common',-np.log(1+total)/15)]:
            x=(mat*np.expm1(w[:,None])).sum(2)
            j=finish(f+x,m+.5*x)
            for label,gate in [('coarse',~s.spec[:,7]),('unc',~s.text[i,k]),('all',i>=0)]:
                use=(D[i,j,k]>2500)&gate
                out[str(r)+tag+label]=score(b,np.where(use,j,k),k)
    return out
if __name__=='__main__':
    data=[compare(ds) for ds in DEV]
    y={k:np.stack([r[k] for r in data]) for k in data[0]}
    disp({k:v for k,v in y.items() if v[2].sum()>=5 or v[2,4]>=10})
