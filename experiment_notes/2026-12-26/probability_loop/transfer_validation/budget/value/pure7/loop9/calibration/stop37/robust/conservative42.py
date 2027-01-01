"""Conservative decision after masked purchases. Keep paid counts separate from output."""
from retain42 import *
from paired42 import strategies

def retain(ds,m,margin=.1):
    b,pos=source(ds)
    new=pos[b.i,m]
    prior=pos[:,0]
    change=evidence(b,m,prior,new).mean(1)
    shift=geo(prior,new)
    revert=(shift>25)&(shift<=2500)&(change < -margin)
    return np.where(revert,0,m)

def evaluate(ds):
    b=source(ds)[0]
    keys=['five','eight','myopic','one_adv','simple','tight']
    for label,c in strategies(ds):
        a,o=controls42(ds,c)
        for margin in [.1,.25]:
            out={k:retain(ds,m,margin) for k,m in a.items()}
            y=score(ds,out)
            z=bootstrap(y,b.group,keys)
            print(ds,label,margin,round((z[:,:2]>0).all((1,2)).mean(),5),'vs8',(y['plan']-y['eight']).sum(0),'other',[(y['plan']-y[k]).sum().item() for k in keys[2:]],flush=True)
if __name__=='__main__':
    for ds in sets:evaluate(ds)
