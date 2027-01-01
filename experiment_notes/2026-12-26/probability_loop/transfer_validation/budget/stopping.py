"""Final stop/verify step following the frozen two-stage planner. No model fitting."""
import numpy as np
def voi(p, reliability=.75):
    """Binary hidden state, symmetric diagnostic test. Reduction in Bayes error."""
    u=reliability
    stop=np.maximum(p,1-p)
    check=np.maximum(p*u,(1-p)*(1-u))+np.maximum(p*(1-u),(1-p)*u)
    return np.maximum(check-stop,0)

def priority(d,ag,city,prior,mode='value',u=.75):
    # d: six direct distances from the medoid. Reserve one vote for the medoid.
    n=np.maximum(0,(d<1e5).sum(-1)-1)
    support=(d<=200).sum(-1)
    # SL opinion, unused mass split equally between the two states.
    p=(np.maximum(support-1,0)+1)/(n+2)
    # Yager combination with one dissenting city vote, weight 2 for ignorance.
    demote=(np.maximum(support-1,0)+2)/(6*(n+2))
    contested=city&(ag>200)
    fine=city&(ag<=25)&(support>=5)
    isolated=(~city)&(support<=1)
    if mode=='old':return prior
    if mode=='rule':
        return np.select([contested,fine,isolated,city],[5.,4.,3.,2.],1.)+.05*prior
    # Conditional on an opportunity for a useful correction, allow a weak
    # observation to be ignored. Fine target: unknown within-city location.
    reg=voi(p-demote,u)
    if mode in ("mixed","street","unanimous","cluster","conflict"):reg=.5*(reg+voi(.5,u))
    if mode=="blend":reg=voi(.25+.5*(p-demote),u)
    if mode=="multi":reg=voi(.25+.5*(p-demote),u)*(1.+(ag>750)+(ag>2500))
    if mode=="street":fine=city&(ag<=25)&((d<=1).sum(-1)>=4)
    if mode=="cluster":fine=city&(ag<=25)&((d<=25).sum(-1)>=5)
    if mode=="unanimous":fine=city&(ag<=25)&(support==6)
    if mode=="conflict":fine=city&(ag<=25)&(support>=5)&(ag>1)
    small=voi(.5,u)*p
    unknown=voi(.5,u)*(1-p)
    value=np.select([contested,fine,isolated],[reg,small,unknown*.5],0.)
    # Keep baseline downstream score residual for ranking equally useful calls.
    return value+.01*(prior-4*city)

def terminal(k,a,ag,city,d,ax,dx,kx,paid,kind='support'):
    na=(d<=200).sum(-1)
    nx=(dx<=200).sum(-1)
    if kind=='old':return k
    redirect=paid&city&(ag>200)&(ax>200)&(kx>200)&(k!=2)&(nx>=na)
    if kind=='strict':redirect&=nx>na
    if kind=='regional':redirect&=ax<=2500
    if kind=='safe':redirect&=(ax<=2500)|(nx>na)
    if kind=='local':redirect&=ax<=750
    k=np.where(redirect,3,k)
    if kind!='no_medoid':
        k=np.where((k==1)&(ag>200)&(ag<=500)&(na>=3),a,k)
    return k

def protect(k,ag,city,dv,av):
    # A paid hierarchy result with no 100-km support should not displace
    # a medoid and city geocode that agree at 25 km.
    return np.where((k==2)&city&(ag<=25)&(av>25)&(dv.min(axis=-1)>100),1,k)
