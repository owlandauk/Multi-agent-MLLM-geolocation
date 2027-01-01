"""Callback-based agents. No labels, archive access, training or extra prompts.

Each callback maps one item to a (lat, lon, country, city, source) record,
except samples and names which each return five records. Item keys must be
stable. One batch shares hard caps on hierarchy and verifier invocations.
"""
import sys
from pathlib import Path
from dataclasses import dataclass
from typing import Callable
import numpy as np
from resolution import ResolutionPlanner,Config
from agents import First,Response,take
from model import prepare_stage,channels,cond,update_stage,x_value,kernel
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'routing_followup'))
from dispatch import center,d,locate,EMPTY,STREETS,CITY_LEVEL,xy,EPS

@dataclass(frozen=True)
class ProposalAgent7B:
    direct:Callable
    samples:Callable
    geocode:Callable
    def propose(self,item):
        pts=[self.direct(item),*self.samples(item)]
        if len(pts)!=6:raise ValueError('Expected six direct coordinates')
        return pts,self.geocode(item)

@dataclass(frozen=True)
class HierarchyAgent7B:
    hierarchy:Callable
    names:Callable

@dataclass(frozen=True)
class VerifierAgent32B:
    verify:Callable

class CoordinatorAgent:
    def __init__(self):
        self.ecg=ResolutionPlanner(Config(floor=25.,mix=0.,ignorance=.015))

    def initial(self,e):
        q,belief=self.ecg.start(e)
        s=prepare_stage(e,'loo_uniform','geometry')
        q=q+s['q']+.2*s['u'].mean(1)
        echo=channels(e,'echo',.75)[0]
        s['post']=cond(s['p'],echo)[1]
        return q,(s,belief)

    def verify_score(self,e,state,mv,resp):
        s,belief=state
        p=update_stage(e,s,mv,resp,'geometry')
        k=self.ecg.review(e,belief,mv,resp)+x_value(p,s['lx'])+2.*e.city
        f=s['p'][mv].cumsum(1)[:,:3]
        clash=np.maximum(0.,-(2*f-1)*(2*kernel(resp.distance)-1)).mean(1)
        quality=np.where(resp.street,1.,np.where(resp.city,.75,.33))
        k[mv]-=.2*clash*quality*(resp.distance<1.e5)*(resp.agreement>=200)
        return k

def distance(a,b):
    return min(d(a,b),1e6)

class FusionAgent:
    def __init__(self,item,proposal,hierarchy):
        self.item=item
        self.direct,self.g=proposal.propose(item)
        self.a=center(self.direct)
        self.hierarchy=hierarchy
        self.v=self.x=EMPTY
        self.names=None
        self.eligible=False

    def decide(self,v_on):
        def read(key):
            if key=='N':
                if self.names is None:self.names=self.hierarchy.names(self.item)
                return self.names
            if key=='V':return self.v
            if key!='X':raise KeyError(key)
            self.eligible=True
            return self.x
        return locate(self.direct,self.g,v_on,read)

def acquire_names(rows,regional=False):
    # The original name gate depends only on the medoid and the initial geocode.
    # Cache these five responses so FusionAgent never buys them a second time.
    n=len(rows)
    out={k:np.zeros(n,dtype=bool if k in ('paid','near') else int)
         for k in ('paid','near','nn','ng','na')}
    if regional:
        out['consensus']=np.zeros(n,bool)
        out['retain']=np.zeros(n,bool)
    for j,r in enumerate(rows):
        need=(d(r.a,r.g)>=1250-EPS and bool(xy(r.g))) if xy(r.a) else not xy(r.g)
        if not need:continue
        r.names=r.hierarchy.names(r.item)
        if len(r.names)!=5:raise ValueError('Expected five sampled geocodes')
        out['paid'][j]=True
        if regional:
            m=center(r.names)
            remote=sum(d(m,t)<=750 for t in r.names)
            nearby=sum(d(r.a,t)<=750 for t in r.direct)
            con=remote>=3 and d(m,r.g)<=750 and d(r.a,m)>2000 and bool(xy(r.a))
            out['consensus'][j]=con
            out['retain'][j]=con and nearby>=4 and nearby>=remote
        for t in r.names:
            a,g=d(t,r.a),d(t,r.g)
            out['nn'][j]+=int(a<1e5)
            out['na'][j]+=int(a<750)
            out['ng'][j]+=int(g<750)
            out['near'][j]|=(t[4] in CITY_LEVEL and g<=200)
    return out

def batch(items,ties,proposal,hierarchy,verifier,v_budget,x_budget,*,strategy=None):
    """Omit strategy for the previous policy or pass a sequential_gain.Sequential."""
    n=len(items)
    if n==0 or len(ties)!=n or len(set(ties))!=n:raise ValueError('Expected one unique tie key per item')
    if not 0<=v_budget<=n or not 0<=x_budget<=n:raise ValueError('Bad budget')
    rows=[FusionAgent(i,proposal,hierarchy) for i in items]
    e=First(np.array([[distance(r.a,c) for c in r.direct] for r in rows]),
            np.array([distance(r.a,r.g) for r in rows]),
            np.array([r.g[4] in CITY_LEVEL for r in rows]),
            np.array([next((j for j,c in enumerate(r.direct) if c is r.a),0) for r in rows]),
            np.asarray(ties))
    if strategy is None:
        controller=CoordinatorAgent()
        q,state=controller.initial(e)
    else:
        from sequential_gain import SequentialPlanner
        controller=SequentialPlanner(strategy)
        nm=acquire_names(rows,strategy.regional or strategy.sl_unresolved)
        q,state=controller.initial(e,nm)
    v=take(q,np.ones(n,bool),e.tie,v_budget)
    paid=[]
    answer=[]
    for r,use in zip(rows,v):
        if use:
            r.v=hierarchy.hierarchy(r.item)
            paid.append(r)
        # A dry X callback marks eligibility. V and N answers are memoized.
        answer.append(r.decide(use))
    eligible=np.array([r.eligible for r in rows])
    resp=Response(np.array([distance(r.a,r.v) for r in paid]),
                  np.array([distance(r.v,r.g) for r in paid]),
                  np.array([r.v[4] in STREETS for r in paid],bool),
                  np.array([r.v[4] in CITY_LEVEL for r in paid],bool),
                  np.full(len(paid),np.nan),~eligible[v])
    k=controller.verify_score(e,state,v,resp)
    x=take(k,eligible,e.tie,min(x_budget,int(eligible.sum())))
    for j in np.flatnonzero(x):
        r=rows[j]
        r.x=verifier.verify(r.item)
        answer[j]=r.decide(v[j])
    if strategy is not None and strategy.regional:
        # A forced name consensus already closes X. Keep a strong local
        # cluster, preferring a paid nearby street over its medoid.
        for j in np.flatnonzero(nm['retain']):
            r=rows[j]
            assert not eligible[j]
            street=v[j] and r.v[4] in STREETS and d(r.a,r.v)<=200
            answer[j]=xy(r.v if street else r.a)
    return answer,dict(V=v,X=x,N=np.array([r.names is not None for r in rows]),eligible=eligible)
