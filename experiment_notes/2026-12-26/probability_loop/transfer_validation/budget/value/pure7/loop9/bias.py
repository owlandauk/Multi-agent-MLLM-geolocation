from sample import *
def prior9(b,s,r=75):
    pts=np.where(s.ok[:,:,None],b.P,np.nan)
    # Use small sphere bins; map basis scores from 7 already-paid calls only.
    lat,lon=np.moveaxis(np.deg2rad(np.nan_to_num(pts)),-1,0)
    xyz=np.stack([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)],axis=-1)
    ids=np.rint(xyz*6371/r).astype(np.int64)
    keys=ids@np.array([100000000,10000,1])
    _,cc=np.unique(keys,return_inverse=True)
    return cc.reshape(s.ok.shape)
def moments(c,s,scope='cohesion',strength=20):
    D=s.D
    valid=s.ok[:,:6]
    inside=(c[:,:,None]==c[:,None,:6])&valid[:,None]
    deg=(D[:,:6,:6]<=750).sum(2)
    if scope=='cohesion':mask=(deg>=4)
    if scope=='specific':mask=s.text[:,:6]
    if scope=='fine':mask=(D[:,:6,:6]<=25).sum(2)>=3
    if scope=='broad':mask=(D[:,:6,:6]<=2500).sum(2)>=4
    if scope=='supported':mask=(D[:,:6,6]<=200)&s.spec[:,6,None]
    if scope=='noisy':mask=(deg>=3)|s.text[:,:6]
    if scope=='vague':mask=(deg>=3)&s.text[:,:6]
    if scope=='high':mask=(deg>=4)&(D[:,:6,6]<=750)
    def count(f):
        h=np.bincount(c[:,:6].ravel(),weights=(valid*f).ravel(),minlength=int(c.max())+1)
        return h[c]-(inside*f[:,None]).sum(2)
    total=count(valid)
    rate=mask[valid].mean()
    return (count(mask)-total*rate)/(total+strength)

def terms(s,sl=True,dst=True):
    finish,m,f,mat,z=stats(s,sl,dst)
    g=correction(s,750,sl)
    gate=~s.spec[:,7]|s.n
    w=mat*np.exp(g*gate[:,None])[:,None]
    offset=f-mat.sum(2)
    far=offset+w.sum(2)
    k=finish(far)
    return finish,m,far,w,z,k

def study(b,s):
    finish,m,f,mat,z,k=terms(s)
    assert np.array_equal(k,decide(s))
    out={}
    for r in [0,25,200,750]:
        c=s.cc if not r else prior9(b,s,r)
        for mask in ['cohesion','specific','fine','broad','supported','noisy','vague','high']:
            g=moments(c,s,mask)
            w=(mat*(np.exp(g[:,None])-1)).sum(2)
            out[str(r)+'_'+mask]=finish(f+w,m+w*.5)
    return out

def screen9(func,ds=DEV):
    out=[]
    for name in ds:
        b=cohort7(name)
        s=visible(b)
        core=decide(s)
        out.append({tag:score(b,k,core) for tag,k in func(b,s).items()})
    return {k:np.stack([r[k] for r in out]) for k in out[0]}
if __name__=='__main__':disp(screen9(study))
