"""Finite two-stage recourse with endogenous opportunity cost for the last action."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'calibration47'))
from supported47 import *
from spatial_world import symbols
from robust42 import lower
from v37_data import take
from lookahead45 import continuation

def inputs48(ds,seed=None,sl=True,dst=True):
    pilot=sample(ds,seed,mode='all')
    rate=estimate(ds,pilot,'lower')
    c=initial_model(ds,pilot,rate,sl,dst)
    v=continuation(ds)[1]
    c.tables.later[1]+=.05*max(2*rate-1,0)**2*(v-(c.p[1]*v).sum(1,keepdims=True))
    w=reprice(c,np.zeros(2))
    w.p=c.p
    w.first=c.first
    return w

def quantity(ds,w):
    b,p=source(ds); i=b.i
    m,o=replay(b,p,w,PRICES,CAP[ds],chunk=256)
    np.testing.assert_array_equal(m,solve(ds,plan(ds)))
    print(ds,'V then N',np.sum((o==2)&(m==3)),'N then V',np.sum((o==1)&(m==3)),
          'N first',np.sum(o==1),'N w/pilot',np.sum(w.pilot&(m==3)))
    for a in (1,2):
        price=np.sort(w.tables.one[:,a-1])[-CAP[ds][a-1]]
        remaining=np.sort(w.tables.one[:,2-a])[-CAP[ds][2-a]]
        active=(o==a)
        y=w.tables.later[a]
        prob=w.p[a]
        vals=(prob*(y>remaining)).sum(1)
        proj=lower(np.maximum(y-remaining,0),prob,.1)
        print(a,'price',price.round(5),'first',np.percentile(w.tables.one[active,a-1],[0,50,100]).round(5),
              'later',np.percentile((y*prob).sum(1)[active],[0,50,100]).round(5),
              'opportunity',np.percentile(proj[active],[0,50,100]).round(5),
              'adaptive',sum(active&(vals>.1)&(vals<.9)), 'all',sum((vals>.1)&(vals<.9)),flush=True)

if __name__=='__main__':
    for ds in sets:quantity(ds,inputs48(ds))
