from headroom25 import *
from duplicate17 import bygroup
from copy import deepcopy
def restored(b,s,loc):
    active=s.v&~s.spec[:,7]&np.isfinite(loc[:,0])
    x=deepcopy(s)
    pos=np.where(s.ok[:,:,None],b.P,np.nan)
    pos[active,7]=loc[active]
    dist=np.nan_to_num(geo(pos[active],loc[active,None]),nan=1.e6)
    x.D[active,7,:]=x.D[active,:,7]=dist
    x.ok[active,7]=True
    x.spec[active,7]=True
    return x,active
def choose25(s,x,k,active,sl=True,dst=True):
    i,D,a=x.i,x.D,x.a
    finish,m,f,mat,z,old=terms(x,sl,dst)
    orig=np.where(k>=14,k-14,k)
    dk=D[i,orig,7]
    n=(D[:,7,:6]<=200).sum(1)
    broad=(D[:,7,:6]<=750).sum(1)
    outs={}
    for tag,c in [('all',i*0+7),('old',old),('rating',np.where(z[4],m+f,-1.e8).argmax(1)),('resolve',finish(f+mat[:,:,7],m+mat[:,:,7]))]:
        gap=D[i,c,orig]
        for label,rule in [('base',i>=0),('raw',orig<6),('verify',n>=1),('multi',n>=2),('relative',n>(D[i,orig,:6]<=200).sum(1)),('weak',~s.text[i,orig]),('strong',x.conf[:,0]>.7),('wide',broad>=3),('unique',s.text[:,7]&(D[:,6,7]>200))]:
            for mode,use in [('fine',gap<=200),('med',(gap>200)&(gap<=2500)),('far',gap>2500)]:
                outs[tag,label,mode]=np.where(active&rule&use&(orig!=c),np.where(c==7,20,c),k)
    return outs
def screen(ds):
    b,s,k,_,_=current24(ds)
    loc=geoinfo(ds).pts[:,0]
    x,active=restored(b,s,loc)
    y=choose25(s,x,k,active)
    h=np.concatenate([b.hit,(geo(loc,b.gt)[:,None,None]<=RADII)],axis=1)
    old=h[s.i,k]
    return {key:bygroup(ds,h[s.i,j]-old) for key,j in y.items()}
if __name__=='__main__':
    data=[screen(ds) for ds in DEV]
    rows={key:np.concatenate([d[key] for d in data]) for key in data[0]}
    for key,v in sorted(rows.items(),key=lambda z:-z[1][:,2].sum())[:9]:print(key,v[:2].sum(0),v[2:].sum(0),(v[2:,2]>0).sum())
    for key,v in rows.items():
        if key[1]=='base' and key[0] in ('all','old'): print(key,v[2:].sum(0))
