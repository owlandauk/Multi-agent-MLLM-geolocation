"""Sensitivity to rare symbolic replies and heavy-tailed error."""
from stress42 import *
def vary(ds):
    data={}
    for eps in [0.,(.1,.25),(.25,.25),(.1,.5)]:
        for revisit in [0.,.5,-.5]:
            c=robust_c(ds,name=.5,revisit=revisit,eps=eps)
            a,o=controls42(ds,c)
            y=score(ds,a)
            data[eps,revisit]=np.stack([(y['plan']-y[k]).sum(0) for k in ['myopic','one_adv','tight','eight']])
    return data
if __name__=='__main__':
    data=[vary(ds) for ds in sets]
    for k in data[0]:
        z=np.stack([r[k] for r in data])
        print(k,'my',z[:,0].sum(1),'matched',z[:,1].sum(1),'tight',z[:,2].sum(1),'dis8',z[3,3],flush=True)
