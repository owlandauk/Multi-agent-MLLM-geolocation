"""Cross-representation consistency of the paid address and the initial views."""
from v46 import *
from check import geoinfo,geo,state,context45,relation,choose,freq
def proposals(ds,m):
    b=source(ds)[0];g=geoinfo(ds);s=state(ds,m);r=s.r
    x=context45(ds,s)
    old=s.q[b.i,choose(s,x,relation(ds,s,x))]
    # Use the hierarchy's top city only when actually queried.
    name=np.where(r.s.v,g.keys[:,1],'')
    words=np.where(r.s.ok,g.named,'')
    valid=(name!='')&r.s.v
    text=(words==name[:,None])&(words!='')
    alt=np.where(valid[:,None],g.pts[:,1],np.nan)
    point=np.where(np.isfinite(r.city[:,0]),r.city[:,0],alt)
    direct=r.x[:,:6]
    near=geo(point[:,None],direct)
    hit_direct=(near<=200).any(1)
    named=text[:,:6].any(1)
    namegroup=text[:,6]|text[:,9:].any(1)
    address=geo(point,r.x[:,7])<25
    independent=named.astype(int)+namegroup
    high=(r.match[:,0]>=.5)&(r.w[:,0]>=.7)
    rare=freq(ds,point)<freq(ds,old)
    unique=(r.s.spec[:,7]&(geo(r.x[:,7],old)<1))
    # A distant name can conflict with the coordinates of the very same reply.
    gap=geo(old,point)
    checks={'joint':named&namegroup,'two':(independent>=1)&address,'geo':hit_direct&address,
            'anchor':text[b.i,b.a]&named,'city_only':named&~hit_direct,
            'qualified':high&(independent>=1),'name_rare':rare&namegroup,
            'specific':named&~r.s.spec[:,7],'street':namegroup&~address&unique,
            'isolated':high&rare&hit_direct,'confirmed':high&namegroup&~r.s.spec[:,7]}
    masks={}
    for k,flag in checks.items():
        for label,band in [('mid',(gap>25)&(gap<=750)),('far',gap>750)]:
            masks[k,label]=valid&flag&band
    return old,point,masks
def screen(ds):
    m=solve(ds,plan(ds))
    old,point,masks=proposals(ds,m)
    d=hits(ds,point)-hits(ds,old)
    return {k:np.r_[v.sum(),d[v].sum(0)] for k,v in masks.items()}
if __name__=='__main__':
    rows=[screen(ds) for ds in sets]
    for k in rows[0]:
        z=np.stack([r[k] for r in rows])
        print(k,z[:,0],z[:,3],z[:,1:].sum(1),z[3,1:])
