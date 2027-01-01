"""Combine expected net hit gain with posterior risk reduction."""
from resolution import *
from model import risk,kernel

@dataclass(frozen=True)
class Joint(Config):
    floor:float=25.
    mix:float=0.
    info:float=1.
    local:float=.2
    ignorance:float=.015
    conflict:float=.0
    echo:float=.75

class JointPlanner(PlannerAgent):
    def start(self,e,agreement=None):
        o=self.opt
        p,u=ResolutionEvidence(o).belief(e,o,agreement)
        v,x=channels(e,'geometry',0.)
        lv=v[:,RING]; lx=x[:,RING]
        pv,post=cond(p,lv)
        xc=(lx*self.xterm).sum(-1)
        priority=(p*(lv*self.vterm).sum(-1)).sum(-1)+o.ignorance*u
        # The state is six rings. Coarse Brier risk uses the last three CDF cuts.
        def risk3(z):
            return risk(np.concatenate([z[...,:3].sum(-1,keepdims=True),z[...,3:]],-1))
        def utility(z,mat):
            po,after=cond(z,mat)
            return risk3(z)-(po*risk3(after)).sum(-1)
        priority+=o.info*utility(p,lv)+o.local*p[:,:3].sum(1)*lv[:,0,0]
        if o.plan and o.lookahead:
            future=(post*xc[:,None,:]).sum(2)+o.info*utility(post,lx[:,None])
            future[:,0]*=e.city&(e.g>1000.)
            priority+=(pv*np.maximum(future,0.)).sum(1)-np.maximum(0,(p*xc).sum(1)+o.info*utility(p,lx))
        echo=channels(e,'echo',o.echo)[0]
        post=cond(p,echo[:,RING])[1]
        if o.routing:priority+=o.routing*(1-agreement)
        return priority,(p,post,xc)

    def review(self,e,belief,mv,response):
        score=super().review(e,belief,mv,response)
        if self.opt.conflict:
            ids=np.flatnonzero(mv)
            f=belief[0][ids].cumsum(1)[:,2:5]
            obs=kernel(response.distance)
            oppose=np.maximum(0.,-(2*f-1)*(2*obs-1)).mean(1)
            use=(response.distance<1.e5)&(response.agreement>=200)
            score[ids]-=self.opt.conflict*oppose*use
        return score
