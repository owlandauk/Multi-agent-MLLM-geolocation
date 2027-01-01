from dv_replay import *
from value32 import forecasts
from diagnostics import diagnose
def run(b):
    frozen(b)
    scores=b.orders
    r=forecasts(*b.f)
    base=b.orders['plan']
    for k,t in r.items():
        if k.endswith(('net','option','fix')):
            scores[k]=t
            scores['tight'+k]=t+.2*r['tight']
            scores['add'+k]=base+t
            scores['mix'+k]=b.orders['pivot']+t if 'pivot' in b.orders else b.orders['neutral']+t
            scores['boost'+k]=base+2*t
    out={}
    for name,q in scores.items():
        x=select(b,q)
        out[name]=b.delta[x].sum(0)
    return out
def sortdelta(s,base='neutral'):
    def merit(k):
        a=(s[k]-s[base]).mean(1)/np.array([2997,4536,16728])[:,None]
        return a.sum(1).min()+a.sum(1).mean()*.6+a[:,4].min()*.35
    return sorted(s,key=merit,reverse=True)
if __name__=='__main__':
    s=compare(run,('123','145','245','345'))
    show(s,sortdelta(s)[:10]+['plan','consensus','rawnet','postnet','postoption','tightpostnet'])
