"""Training-free opinion strengths and value-based reallocation for a paid local V."""
from dataclasses import dataclass
from agents import R, BASE, RING, action_terms, cond, channels, np
from model import risk, kernel, x_value, update_stage, take

@dataclass(frozen=True)
class Variant:
    strength:str='fixed'
    protect:str='off'
    lookahead:bool=True
    feedback:bool=True
    dst:bool=True
    sl:bool=True
    forecast:bool=False

def strength(e,kind):
    # Pre-action quantities only. Count agreement after removing the medoid vote.
    ok=e.d<1e5
    ok[np.arange(len(ok)),e.medoid]=False
    n=np.maximum(1,ok.sum(1))
    tight=((e.d<=200)&ok).sum(1)/n
    local=(e.g<=200)&e.city
    dup=((e.d<=1)&ok).sum(1)/n
    if kind=='fixed':return 2.,2.
    if kind=='raw':return 0.,0.
    if kind=='light':return 0.,1.
    if kind=='split':return .5,2.
    if kind=='dispersion':return 2*(1-tight),2.
    if kind=='agreement':return 2*tight,2.
    if kind=='duplicates':return 2*dup,1.
    if kind=='vacant':return 2.*(~e.city),1.
    if kind=='local':return 2.*local,1.
    if kind=='conflict':return 2.*(e.city&~local),1.
    if kind=='remote':return 2.*(~local),2.
    if kind=='corroborated':return 2.*local,2.*local
    raise KeyError(kind)

def belief(e,w,opt,fine):
    ok=e.d<1e5
    ok[np.arange(len(ok)),e.medoid]=False
    valid=(e.city&(e.g<1e5))[:,None]
    base=BASE if fine else BASE[2:]
    def opinion(dist,mask,weight,scale):
        vals=1/(1+(np.hypot(dist,scale)[...,None]/R)**2) if fine else kernel(dist)
        y=(vals*mask[...,None]).sum(1)
        n=mask.sum(1,keepdims=True)
        den=np.where(n>0,n+np.asarray(weight).reshape(-1,1),1.)
        a,b=y/den,(n-y)/den
        return a,b,1-a-b
    a,b,u=opinion(e.d,ok,w[0],25.)
    c,d,v=opinion(e.g[:,None],valid,w[1],10.)
    if opt.dst:
        U=u*v+a*d+b*c
        F=a*c+a*v+u*c+U*base
    else:
        U=.5*(u+v)
        F=.5*(a+c)+U*base
    F=np.maximum.accumulate(np.clip(F,0.,1.),axis=1)
    p=np.diff(np.column_stack([np.zeros(len(ok)),F,np.ones(len(ok))]),axis=1)
    return p,U.mean(1)

class AdaptivePlanner:
    def __init__(self,opt=Variant()):
        self.opt=opt
    def initial(self,e):
        opt=self.opt
        w=strength(e,opt.strength if opt.sl else 'raw')
        p,u=belief(e,w,opt,False)
        pf,uf=belief(e,w,opt,True)
        v,x=channels(e,'geometry',0.)
        obs,post=cond(p,v)
        obsf,postf=cond(pf,v[:,RING])
        gain=risk(p)-(obs*risk(post)).sum(1)+.2*p[:,0]*v[:,0,0]
        xc=(x[:,RING]*action_terms('X',1.)).sum(-1)
        vf=(pf*(v[:,RING]*action_terms('V',1.)).sum(-1)).sum(-1)
        if opt.lookahead:
            future=np.maximum(0,x_value(post,x[:,None])-.003)
            future[:,0]=0
            gain=gain+(obs*future).sum(1)-np.maximum(0,x_value(p,x)-.003)
            fut=(postf*xc[:,None,:]).sum(2)
            fut[:,0]*=e.city&(e.g>1000.)
            if opt.forecast:
                # Discount continuation when a local observation would settle the case.
                fut[:,0]=0.
            vf=vf+(obsf*np.maximum(fut,0.)).sum(1)-np.maximum(0,(pf*xc).sum(1))
        echo=channels(e,'echo',.75)[0]
        q=gain+.2*u+vf+.015*uf
        return q,(p,cond(p,echo)[1],x,pf,postf,xc)
    def verify_score(self,e,state,mv,r):
        p,post,x,pf,postf,xc=state
        feedback='full' if self.opt.feedback else 'off'
        a=update_stage(e,dict(p=p,post=post),mv,r,'geometry',feedback)
        af=update_stage(e,dict(p=pf,post=postf),mv,r,'geometry','discount' if self.opt.feedback else 'off')
        score=x_value(a,x)+(af*xc).sum(1)+4.*e.city
        f=p[mv].cumsum(1)[:,:3]
        clash=np.maximum(0.,-(2*f-1)*(2*kernel(r.distance)-1)).mean(1)
        rel=np.where(r.street,1.,np.where(r.city,.75,.33))
        score[mv]-=.2*clash*rel*(r.distance<1.e5)*(r.agreement>=200)
        # Reallocate X when V agrees locally, despite a distant unconfirmed city.
        mode=self.opt.protect
        if mode!='off':
            local=(r.distance<=200)&(e.g[mv]>1000.)&e.city[mv]
            support=(e.d[mv]<=200).sum(1)
            if mode=='all':guard=local
            elif mode=='street':guard=local&r.street
            elif mode=='tight':guard=local&r.street&(r.distance<=25)
            elif mode=='majority':guard=local&r.street&(support>=4)
            elif mode=='supported':guard=local&r.street&(support>=2)
            elif mode=='posterior':guard=local&r.street&(af[mv,:3].sum(1)>=.5)
            elif mode=='unconfirmed':guard=local&r.street&(support<4)
            elif mode=='isolated':guard=local&r.street&(support<2)
            else:raise KeyError(mode)
            score[mv]-=8.*guard
        return score
