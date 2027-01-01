"""Label-free observation calibration, followed by scoring of frozen decisions."""
from stability import *

COHORTS=('im2gps3k','yfcc4k','complete','disjoint')

def counts(cuts,outcome):
    groups=np.digitize(cuts,np.linspace(0,1,11)[1:-1])
    return np.bincount(groups,weights=outcome-cuts,minlength=10)

def scores(pred,truth):
    pred=pred.clip(1e-10,1-1e-10)
    if pred.ndim==1:
        return np.array([np.mean((pred-truth)**2),np.mean(-truth*np.log(pred)-(1-truth)*np.log(1-pred)),
                         np.abs(counts(pred,truth)).sum()/len(pred),pred.mean(),truth.mean()])
    err=pred-np.eye(pred.shape[1])[truth]
    return np.array([np.mean((err**2).sum(1)),-np.mean(np.log(pred[np.arange(len(truth)),truth]))])

def pilot_x(pred,pilot,events):
    # Beta prior on an unknown odds multiplier. Use the same paid X subset
    # regardless of which probability forecast is being evaluated.
    pos=events.sum(); expected=pred[pilot].sum()
    ratio=(pos+1)/(expected+1)*(pilot.sum()-expected+1)/(pilot.sum()-pos+1)
    return pred*ratio/(1-pred+pred*ratio)

def stat(b):
    pl=upfront(b)
    p=calibrate_v(b,pl,grouped=False)
    obs=b.z[~pl]
    result={'V':np.stack([scores(y[~pl],obs) for y in [b.p,p]]),
            'n':np.array([len(pl),int(b.vquota),pl.sum(),int(b.xquota),b.limit,b.ref_count])}
    # Fixed schedule for calibration comparisons. All three estimators face the
    # same selection bias and the same test queries. Pilot responses cost calls.
    a=actions(b,b.vscore,b.ranks[:,:,0])
    x=a%2==1; v=a//2
    assert (v[pl]==1).all()
    px=x&(b.tieid%5==0)
    test=x&~px
    for key,j in [('novel',2),('switch',1),('adopt',5)]:
        raw=np.where(v,b.stats[b.i,b.z,6+j],(p*b.stats[:,:,j]).sum(1))
        actual=b.actual[b.i,v*6+j]
        pooled=np.where(v,b.avg[6+j],b.avg[j])
        adjusted=pilot_x(raw,px,actual[px])
        result[key]=np.stack([scores(t[test],actual[test]) for t in (pooled,raw,adjusted)])
    r=model(b,p,post=True)
    act=actions(b,pl*100+r.q,r.x)
    for k,j in [('dv',a),('bellman',act)]:
        start=j//2
        call=j%2==1
        sym=b.actual[b.i,39+start].astype(int)
        new=(sym>0)&call
        selected=new.copy()
        if k=='bellman':
            accepted=np.where(start,r.second[b.i,b.z,sym],r.first[b.i,sym])
            selected&=accepted
        move=(b.out[j,b.i]-b.out[2*start,b.i])
        result[k+'new']=np.r_[new.sum(),selected.sum(),(move[selected]>0).sum(),(move[selected]<0).sum(),move[selected].sum(0)]
        result[k+'reject']=np.r_[(new&~selected).sum(),move[new&~selected].sum(0)]
        result[k+'x']=np.r_[call.sum(),move[~new|selected].sum(0)]
        if k=='dv':
            truth=move.sum(1)
            raw=np.where(v,b.stats[b.i,b.z,15],(p*b.stats[:,:,14]).sum(1))
            result['net']=np.r_[raw[x].sum(),truth[x].sum()]
    return result

def diagnose(name):
    rows=[stat(read(name,c)) for c in COMB]
    return {k:np.mean([row[k] for row in rows],0) for k in rows[0]}

def show(name):
    data=[]
    for c in COMB:
        with np.load(RESULT/name/(c+'.npz')) as file:
            assert str(file['version'])==signature()
            data.append(file['d'])
    d=np.mean(data,axis=0)
    def report(key,t):
        boot=t[1:]
        lo,hi=np.percentile(boot.mean(1),[2.5,97.5])
        print(key, np.round(t[0],3),'mean %.4f, CI [%.4f,%.4f], win %.4f, all5 %.5f'%(
            t[0].mean(),lo,hi,(boot.mean(1)>1.e-10).mean(),(boot.min(1)>1.e-10).mean()))
    for key in ['dv','bellman','one_step','prior','all_new']:
        report(key,d[:,NAMES.index(key)])
    for key in ['one_step','prior','matched_neutral','matched_dv','dv','neutral','consensus','agreement','all_new']:
        report('B-'+key,d[:,0]-d[:,NAMES.index(key)])
    for key in ['no_new_x','neutral','consensus','agreement']:
        report('dv-'+key,d[:,5]-d[:,NAMES.index(key)])
    print('combos',np.sum(np.stack(data)[:,0].min(2)>1e-10,axis=0))

if __name__=='__main__':
    for name in sys.argv[2:] or COHORTS:
        print(name)
        if sys.argv[1]=='paired':show(name)
        else:
            for tag,v in diagnose(name).items():print(tag,v.round(4))
