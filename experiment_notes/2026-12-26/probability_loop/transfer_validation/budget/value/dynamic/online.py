"""Prequential probability checks. Outcome here is an observable response, never a label."""
from metrics import *

def bins(b,v):
    # z is available only on the paid V branch.
    path=np.where(v,b.z,6)
    return [np.zeros(len(v),int),path,path*14+b.ctx[:,0],b.ctx[:,0],path*512+b.ctx[:,1]]

def predict(obs,groups,prior,known):
    """Alternative Bernoulli models updated only from responses already bought.
    The second half of a batch cannot affect forecasts in its first half."""
    pmodels=[prior]
    for g in groups:
        keys=g[known]
        n=np.bincount(keys,minlength=g.max()+1)[g]
        count=np.bincount(keys,weights=obs,minlength=g.max()+1)[g]
        pmodels.append((count+4*prior)/(n+4))
    return np.stack(pmodels,axis=1)

def forecasts(b,v,x,j,t):
    # Freeze all requests. Only use the chosen path and already paid V pilot.
    f=calibrate_v(b,upfront(b),grouped=False)
    raw=np.where(v,b.stats[b.i,b.z,6+j],(f*b.stats[:,:,j]).sum(1)).clip(1e-8,1-1e-8)
    base=np.where(v,b.avg[6+j],b.avg[j])
    groups=bins(b,v)
    bucket=b.tieid%5
    past=np.zeros(len(v),bool)
    result=np.zeros((len(v),6))
    result[:,0]=base;result[:,1]=raw
    logw=np.zeros(2+2*len(groups))
    for k in range(5):
        ids=x&(bucket==k)
        P=np.column_stack([predict(t[past],groups,source,past)[ids] for source in (base,raw)])
        P=P.clip(1e-8,1-1e-8)
        weight=np.exp(logw-logw.max())
        result[ids,2]=P@(weight/weight.sum())
        result[ids,3]=P.mean(1)
        result[ids,4]=P[:,3]
        result[ids,5]=P[:,len(groups)+1+3]
        # Reveal one batch only after predictions have been made for all of it.
        logw+=np.log(np.where(t[ids,None],P,1-P)).sum(0)
        past|=ids
    return result

def evaluate_obs(b):
    a=actions(b,b.vscore,b.ranks[:,:,0])
    x=a%2==1; v=a//2
    test=x&(b.tieid%5!=0)
    vals=[]
    for j in (2,1,5):
        t=b.actual[b.i,6*v+j]
        p=forecasts(b,v,x,j,t)
        vals.append(np.stack([scores(c[test],t[test]) for c in p.T]))
    return np.stack(vals)

if __name__=='__main__':
    for name in sys.argv[1:] or DS:
        d=np.mean([evaluate_obs(read(name,c)) for c in COMB],0)
        print(name,'Brier, pooled/conditioned/BMA/average/group/group+cond')
        print(d[:,:,0].round(5));print('adopt', d[2,:,[2,3,4]].round(4))
