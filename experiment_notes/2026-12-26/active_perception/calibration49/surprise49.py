"""Attenuate continuation gains under surprising first replies using a contamination model."""
from split49 import *
def robust49(ds,w):
    # Untrusted model: no information about the clustering beyond free views.
    # Trusted model: conditional reply law. Mix using the same ten percent
    # contamination prior as the frozen robust Bellman update.
    cond=law49(ds)
    marginal=(w.p[1][:,:,None]*cond).sum(1,keepdims=True)
    probability=.9*cond+.1*marginal
    trust=.9*cond/probability.clip(1.e-12)
    residual=np.arange(6)/5-(cond@(np.arange(6)/5))[:,:,None]
    base=w.tables.later[1][:,:,None]-.01*residual
    later=np.minimum(base,0)+np.maximum(base,0)*trust
    p=w.p[1][:,:,None]*probability
    gross=w.first[1][:,:,None]+np.maximum(0,later)
    q=lower(gross.reshape(len(p),-1),p.reshape(len(p),-1),.1)-np.maximum(w.tables.one[:,1],0.)
    return q,later
def compare(ds,seed):
    w=inputs48(ds,seed)
    q,later=robust49(ds,w)
    base=w.tables.one
    plain,uncompensated=backup49(ds,w)
    return dict(plan=route(ds,w,q,later),
        split=route(ds,w,plain,uncompensated),v47=solve(ds,w),
        myopic=route(ds,w,base[:,0],later),
        one_adv=route(ds,w,base[:,0]-np.maximum(0,base[:,1]),later),
        static=static(ds,w))
if __name__=='__main__':
    for ds in ('im2gps3k','yfcc4k','disjoint','complete'):
        quantify(ds,compare,seeds=range(1000,1048))
