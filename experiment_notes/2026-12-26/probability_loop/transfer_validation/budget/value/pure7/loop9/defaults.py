from locked9 import *
from gaz import geoinfo
from scipy.special import expit
from functools import lru_cache

def fields(b,s,a):
    # Country x local text, or location rounded to one degree as competing biases.
    city=np.where(s.ok,a.named,'')
    return {'city':city,'local':prior9(b,s,100),'country':s.cc,'region':prior9(b,s,1000)}

def counts9(s,cc,mask,sl=True,alpha=5):
    val=s.ok[:,:6]
    _,c=np.unique(cc,return_inverse=True)
    c=c.reshape(cc.shape)
    eq=(c[:,:,None]==c[:,None,:6])&val[:,None]
    def count(f):
        h=np.bincount(c[:,:6].ravel(),weights=(val*f).ravel(),minlength=int(c.max())+1)
        return h[c]-(eq*f[:,None]).sum(2)
    total=count(val)
    num=count(mask)
    base=mask[val].mean()
    rate=(num+base*alpha)/(total+alpha) if sl else np.where(total>0,num/total.clip(1),base)
    return rate,base,total

def per_draw(s,metric):
    D=s.D[:,:6,:6];i=s.i
    own=np.eye(6,dtype=bool)
    # Agreement of the other five draws, omitting the draw being scored.
    vote=(D<750)&~own
    other=(vote.sum((1,2))[:,None]-2*vote.sum(1))/20
    if metric=='other':return other
    if metric=='duplicate':return (D<25).sum(2)>=3
    if metric=='echo':return vote.sum(1)/5-other
    if metric=='text':return (s.text[:,:6].sum(1,keepdims=True)-s.text[:,:6])/5
    if metric=='mixed':return ((other>.5)&(s.D[:,:6,6]<750))
    if metric=='exclusive':return (other<.2)&(vote.sum(1)<=1)
    if metric=='confirmation':return (s.D[:,:6,6]<200)&s.spec[:,6,None]
    if metric=='off':return (s.D[:,:6,6]>2500)&s.spec[:,6,None]

def adjust9(b,s,delta,state):
    finish,m,f,mat,z,k=state
    w=(mat*np.expm1(delta[:,None])).sum(2)
    return finish(f+w,m+w*.5)

def test9(name):
    b=cohort7(name);s=visible(b);a=geoinfo(name)
    data=fields(b,s,a)
    state=terms(s)
    out={}
    for t,cc in data.items():
        for metric in ['other','duplicate','echo','text','mixed','exclusive','confirmation','off']:
            mask=per_draw(s,metric)
            rate,base,n=counts9(s,cc,mask,alpha=24)
            r=(rate-base)*(-1 if metric in ('off','exclusive') else 1)
            k=adjust9(b,s,r,state)
            out[t+metric]=score(b,k,state[-1])
    return out
if __name__=='__main__':
    data=[test9(name) for name in DEV]
    y={k:np.stack([r[k] for r in data]) for k in data[0]}
    disp({k:v for k,v in y.items() if v[:,4].min()>=-2 and v[2].sum()>=10})
