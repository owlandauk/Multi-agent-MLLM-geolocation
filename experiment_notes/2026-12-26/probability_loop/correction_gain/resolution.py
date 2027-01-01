"""Second, retrospective pass. Distinguish repeated city centres from street evidence."""
from agents import EvidenceAgent,PlannerAgent,Options,R,cond,RING,channels,dataclass,np

@dataclass(frozen=True)
class Config(Options):
    floor:float=10.
    geo_floor:float=10.
    routing:float=0.

class ResolutionEvidence(EvidenceAgent):
    def opinion(self,dist,mask,weight):
        # The direct family and the single geocode have different resolution.
        err=self.opt.geo_floor if dist.shape[1]==1 else self.opt.floor
        return super().opinion(np.hypot(dist,err),mask,weight)
    def __init__(self,opt):
        self.opt=opt

class ResolutionPlanner(PlannerAgent):
    def start(self,e,agreement=None):
        o=self.opt
        p,u=ResolutionEvidence(o).belief(e,o,agreement)
        v,x=channels(e,'echo',o.mix)
        lv=v[:,RING]; lx=x[:,RING]
        pv,post=cond(p,lv)
        xgain=(lx*self.xterm).sum(-1)
        priority=(p*(lv*self.vterm).sum(-1)).sum(-1)+o.ignorance*u
        if o.plan and o.lookahead:
            future=(post*xgain[:,None,:]).sum(2)
            future[:,0]*=e.city&(e.g>1000.)
            priority+=(pv*np.maximum(future,0.)).sum(1)-np.maximum(0,(p*xgain).sum(1))
        if o.routing:priority+=o.routing*(1-agreement)
        return priority,(p,post,xgain)

