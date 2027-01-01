"""Unlabelled calibration on paid pilot replies, assessed on subsequent replies."""
from headroom25 import *

def bins25(b):
    i,a=b.i,b.a
    d=b.D[i,a,:7]
    n=(d[:,:6]<200).sum(1)
    g=b.co[:,6]
    c=b.co[i,a]
    spec=b.spec[:,6]
    same=(c==g)&(g!=0)
    detail=b.text[:,:6].sum(1)
    country=np.where((g==0)|~spec,c,g)
    cells={'country':country,'medoid':c,'geo':g,'common':(g==c)*(g+1),
           'strength':country*2+spec,'agree':country*2+same,
           'internal':c*3+np.searchsorted([1,4],n),
           'text':detail*2+spec,'same':same*2+spec,
           'number':n*7+detail}
    return cells
def adjust25(prior,cell,first,answer,reg=32,mode='relative'):
    ix=np.unique(cell,return_inverse=True)[1]
    obs_mass=np.zeros((ix.max()+1,8))
    exp_mass=np.zeros_like(obs_mass)
    np.add.at(obs_mass,ix[first],answer)
    np.add.at(exp_mass,ix[first],prior[first])
    if mode=='relative':
        pseudo=reg*(.5*answer.mean(0)+.5/8)
        out=prior*((obs_mass+pseudo)/(exp_mass+pseudo))[ix]
    elif mode=='absolute':
        out=prior*reg+obs_mass[ix]
    elif mode=='residual':
        out=prior+(obs_mass-exp_mass)[ix]/(obs_mass.sum(1,keepdims=True)[ix]+reg)
        out=np.maximum(out,prior*.1)
    else:raise ValueError(mode)
    return out/out.sum(1,keepdims=True)
def variants(b,p):
    first=first_wave(b)
    ans=np.eye(8)[obs(b)[first]]
    yield 'current',p
    for name,c in bins25(b).items():
        for mode in ('relative','absolute','residual'):
            yield (name,mode),adjust25(p,c,first,ans,mode=mode)
def evaluate(ds):
    src=cohort7(ds)
    b,s,k,t,m=current24(ds)
    p,u,_=forecast(ds)
    post=updated(src,p)
    hold=~first_wave(src)
    z=obs(src)[hold]
    i=src.i
    old=b.hit[i,k]
    out={}
    for key,prior in variants(src,post):
        q,now,n=route22(src,prior,u)
        sel=routes(src,q,n)
        pred=prior[hold]
        loss=-np.log(pred[np.arange(len(z)),z].clip(1.e-9)).mean()
        brier=((pred-np.eye(8)[z])**2).sum(1).mean()
        h=b.hit[i,t[sel,i]]
        my=b.hit[i,simulate(b,t,now,n)]
        out[key]=np.r_[loss,brier,(h-old).sum(0),(h-my).sum(),(m!=sel).sum()]
    return out
if __name__=='__main__':
    data=[evaluate(ds) for ds in DEV]
    y={key:np.stack([d[key] for d in data]) for key in data[0]}
    for key,v in sorted(y.items(),key=lambda z:z[1][:,0].sum())[:12]:
        print(key,np.round(1000*(v[:,0]-y['current'][:,0]),2),np.round(1000*(v[:,1]-y['current'][:,1]),2),v[:,2:7].sum(1).astype(int),v[:,7].astype(int))
