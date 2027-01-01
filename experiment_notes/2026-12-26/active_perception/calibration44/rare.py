from score import *
from final43 import hits
from test_scores import metrics

@lru_cache(None)
def prior(ds):
    label=ds if ds!='disjoint' else 'complete'
    target=source(label)[0];cloud=[]
    for src in sets[:3]:
        if src==label:continue
        w=source(src)[0]
        keep=~(np.isin(w.tie,target.tie)|np.isin(w.group,target.group))
        anchors=w.P[w.i,w.a]
        cloud.append(anchors[keep&np.isfinite(anchors).all(1)])
    x=np.concatenate(cloud)
    # Empirical chance agreement between two independent images, not ground truth.
    d=geo(x,np.roll(x,len(x)//2,axis=0))
    return (d[:,None]<=RADII).mean(0)

def project(ds,y,mode='prior'):
    a=prior(ds)
    if mode=='scale':a=np.sqrt(a)
    if mode=='half':a=.5
    p=y.pro+y.ignorance*a
    # A single prediction must have nested distance events.
    return np.maximum.accumulate(p,axis=2)

def investigate(ds):
    m,p=freeze(ds);s=state(ds,m);r=s.r
    op=opinions(s);y=fuse(op)
    truth=hits(ds,p)
    print(ds,prior(ds).round(3),[(mode,np.round(np.mean(metrics(project(ds,y,mode)[:,0],truth),1),4)) for mode in ('half','prior','scale')],flush=True)
    prob=project(ds,y)
    delta=prob-prob[:,:1]
    near=np.stack([(s.d[:,:,sl]<=200).any(2) for sl in s.fam],2)
    tight=np.stack([(s.d[:,:,sl]<=25).any(2) for sl in s.fam],2)
    k=np.arange(s.q.shape[1])
    f=freq(ds,s.q)
    strength=(near.sum(2)>=2)
    rarity=np.log(f[:,:1]/f)
    tags={'all':strength,'name':near[:,:,1],'V':near[:,:,2],'tight':tight.sum(2)>=2,
          'G':(s.d[:,:,12]<=25)&r.s.spec[:,6,None],
          'precise':(s.d[:,:,18]<=25)&r.s.spec[:,7,None],
          'solo':near.sum(2)==1,'verified':(tight[:,:,0]&tight[:,:,1]),
          'orphan':strength&(near.sum(2)[:,:1]<2)}
    rows={}
    for tag,gate in tags.items():
        for band,where in [('remote',s.gap>750),('mid',(s.gap>25)&(s.gap<=750)),('fine',(s.gap>1)&(s.gap<=25))]:
            active=where&s.valid&gate
            for ratio in (1,10,50):
                value=delta.mean(2)+np.clip(rarity,-5,5)*.02
                j=np.where(active&(rarity>np.log(ratio)),value,-100).argmax(1)
                move=hits(ds,s.q[r.i,j])-truth
                for cut in (-.05,.05,.15):
                    yes=(j!=0)&(value[r.i,j]>cut)
                    rows[tag,band,ratio,cut]=np.r_[yes.sum(),move[yes].sum(0)]
    return rows

if __name__=='__main__':
    data=[investigate(ds) for ds in sets]
    allz={k:np.stack([r[k] for r in data]) for k in data[0]}
    for band in ['remote','mid','fine']:
        for k,z in sorted([(k,z) for k,z in allz.items() if k[1]==band],key=lambda t:(t[1][:3,1:].sum(1)/[2997,4536,21423]).sum(),reverse=True)[:5]:
            print(k,z[:,0],z[:,1:].sum(1),z[:,3],z[3,1:])
