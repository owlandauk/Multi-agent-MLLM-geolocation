from inspect13 import *
from gaz import geo

def evidence13(b,s,g):
    # All fields are observable only when the hierarchy query was made.
    v=s.v
    pts=np.where(v[:,None,None],g.pts,np.nan)
    dp=geo(np.where(s.ok[:,:,None],b.P,np.nan)[:,:,None],pts[:,None])
    valid=np.isfinite(dp)&s.ok[:,:,None]&v[:,None,None]
    return np.where(valid,dp,1.e6)

def latent(name):
    b,s,k,t=current(name)
    i,D,a=s.i,s.D,s.a
    g=geoinfo(name);dist=evidence13(b,s,g)
    out={}
    for j in [0,1,2]:
        d=dist[:,:,j]
        available=(d.min(1)<1.e5)&s.v
        new=geo(b.gt,g.pts[:,j])[:,None]<=RADII
        delta=new-b.hit[i,k]
        raw=(d[:,:6]<200).sum(1)
        close=(d[:,:6]<25).sum(1)
        far=(d[:,:6]<750).sum(1)
        support=(d[:,6]<200)|(close>=1)
        text=s.text[i,k]
        agreement=(geo(g.pts[:,1],g.pts[:,2])<=750)&available
        for tag,w in [('text',text),('unknown',~text),('direct',k<6),('noncity',~s.spec[i,k]),('tight',close>=2),('loose',raw>=2),('fresh',far>=2),('high',g.conf[:,j]>.7),('second',agreement),('rank',s.conf[:,2]>.75),('rare',raw<=1),('shift',s.street),('echo',support),('agree',s.conf[:,0]>.75),('new',~s.spec[:,7])]:
            for label,gate in [('local',d[i,k]<=200),('very',(d[i,k]>25)&(d[i,k]<=200)),('mid',(d[i,k]>200)&(d[i,k]<=750)),('region',(d[i,k]>750)&(d[i,k]<=2500)),('far',d[i,k]>2500)]:
                use=available&w&gate
                out[(j,tag,label)]=delta[use].sum(0)
    return out
if __name__=='__main__':
    data=[latent(ds) for ds in DEV]
    y={k:np.stack([r[k] for r in data]) for k in data[0]}
    for k,v in sorted(y.items(),key=lambda kv:-kv[1].sum()):
        if v.sum()>=4:print(k,v.ravel())
