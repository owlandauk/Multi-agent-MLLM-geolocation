"""Training-free, finite-horizon allocation. No dataset or label access."""
from dataclasses import dataclass
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'observation_control'))
from model import First, Response, take, channels, cond

R=np.array([1.,25.,200.,750.,2500.])
BASE=np.array([.02,.12,.25,.5,.75])
# Latent true radius ring vs the six-coordinate medoid. Observation bins
# describe distance from the same medoid, measured before terminal selection.
RING=np.array([0,0,0,1,2,3])
OLD_HIT=(np.arange(6)[:,None]<=np.arange(5))
# For a plausible replacement, assume a mixture of a successful targeting
# observation and a distractor. Entries specify the conditional CDF after
# switching, in a compatible region, across the five evaluation thresholds.
V_LOCAL=np.array([.18,.73,1.,1.,1.])
X_LOCAL=np.array([.06,.53,1.,1.,1.])
X_REGIONAL=np.array([.01,.18,.52,.86,.98])
X_REMOTE=np.array([.005,.10,.35,.64,.90])

@dataclass(frozen=True)
class Options:
    sl:bool=True
    dst:bool=True
    plan:bool=True
    graph:bool=False
    strength:float=2.
    mix:float=.5
    harm:float=1.
    protect:bool=True
    ignorance:float=0.
    lookahead:bool=True
    update:bool=True

class EvidenceAgent:
    @staticmethod
    def opinion(dist,mask,weight):
        val=1./(1+(dist[...,None]/R)**2)
        n=mask.sum(1,keepdims=True)
        s=(val*mask[...,None]).sum(1)
        z=np.where(n>0,n+weight,1.)
        return s/z,(n-s)/z,np.where(n>0,weight/z,1.)

    def belief(self,e,opt,agreement):
        ok=e.d<1e5
        ok[np.arange(len(ok)),e.medoid]=False
        w=opt.strength if opt.sl else 0.
        a,b,u=self.opinion(e.d,ok,w)
        c,d,v=self.opinion(e.g[:,None],(e.city&(e.g<1.e5))[:,None],w)
        if opt.graph:
            # One edge per direct proposal to its claimed country. Unknown
            # membership is neutral. Avoid counting aliases as distinct nodes.
            trust=.5+.5*agreement[:,None]
            c,d=c*trust,d*trust
            v=1-c-d
        if opt.dst:
            unknown=u*v+a*d+b*c
            cdf=a*c+a*v+u*c+BASE*unknown
        else:
            unknown=.5*(u+v)
            cdf=.5*(a+c)+BASE*unknown
        cdf=np.maximum.accumulate(np.clip(cdf,0.,1.),axis=1)
        p=np.diff(np.column_stack([np.zeros(len(ok)),cdf,np.ones(len(ok))]),axis=1)
        return p,unknown.mean(1)

def action_terms(action,harm):
    # Rows are true error rings, columns are near / intermediate / distant observations.
    # A rejected answer leaves the estimate unchanged. Outside the compatible
    # ring range the old estimate is retained or can suffer a false override.
    new=np.broadcast_to(OLD_HIT[:,None,:],(6,3,5)).astype(float).copy()
    adopt=np.zeros((6,3))
    if action=='V':
        # Only a local V or a supported refinement can override the anchor.
        new[:3,0]=V_LOCAL
        adopt[:3,0]=1.
        new[3,0]=[0.,.01,.12,.9,1.]
        adopt[3,0]=.8
        new[2:4,1]=[.06,.35,.78,.97,1.]
        adopt[2:4,1]=.12
    else:
        new[:3,0]=X_LOCAL
        adopt[:3,0]=1.
        new[3,0]=[0.,.01,.10,.88,1.]
        adopt[3,0]=1.
        new[2:5,1]=X_REGIONAL
        adopt[2:5,1]=[.04,.18,.25]
        new[4:,2]=X_REMOTE
        adopt[4:,2]=[.04,.12]
        # Rare mistaken region switch when the incumbent was correct.
        new[:3,2]=[0.,0.,0.,0.,.05]
        adopt[:3,2]=.015
    correct=new*(~OLD_HIT[:,None,:])
    broken=(1-new)*OLD_HIT[:,None,:]
    return adopt*(correct-harm*broken).mean(2)

class PlannerAgent:
    def __init__(self,opt=Options()):
        self.opt=opt
        self.vterm=action_terms('V',opt.harm)
        self.xterm=action_terms('X',opt.harm)

    def start(self,e,agreement=None):
        o=self.opt
        p,u=EvidenceAgent().belief(e,o,agreement)
        v,x=channels(e,'echo',o.mix)
        lv=v[:,RING]; lx=x[:,RING]
        pv,post=cond(p,lv)
        xgain=(lx*self.xterm).sum(-1)
        priority=(p*(lv*self.vterm).sum(-1)).sum(-1)+o.ignorance*u
        if o.plan and o.lookahead:
            future=(post*xgain[:,None,:]).sum(2)
            # V near A usually closes X. A distant city can keep it open.
            future[:,0]*=e.city&(e.g>1000.)
            priority+=(pv*np.maximum(future,0.)).sum(1)-np.maximum(0,(p*xgain).sum(1))
        return priority,(p,post,xgain)

    def review(self,e,belief,mv,response):
        p,post,xgain=belief
        updated=p.copy()
        ids=np.flatnonzero(mv)
        assert len(ids)==len(response.distance)
        if self.opt.plan and self.opt.update:
            z=np.searchsorted([200.,750.],response.distance)
            # Low precision responses provide weaker evidence.
            rel=np.where(response.street,1.,np.where(response.city,.75,.25))
            rel*=response.distance<1.e5
            updated[ids]+=rel[:,None]*(post[ids,z]-p[ids])
        score=(updated*xgain).sum(1)
        if self.opt.protect:score+=2.*e.city
        return score

def membership(countries,g):
    valid=(countries!='')&(g[:,None]!='')
    n=valid.sum(1)
    return np.where(n,((countries==g[:,None])&valid).sum(1)/np.maximum(n,1),1.)

