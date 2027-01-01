"""Diagnostic after allocation: paid call predictions versus realized five-radius gains."""
import numpy as np
from blend_bellman import (hybrid_world, combined, run, source, sets, score, cost,
                           evaluation2, after_v)
from candidate_stop37 import event_n

def diagnose(ds,price=.014):
    b=source(ds)[0]
    prices=np.array([4.412/14.1054,1.])*price
    c=combined(ds,hybrid_world(ds),prices,.5,.5,.5)
    arms,o=run(ds,c,b.vlim/len(b.i),price,True,chunk=256)
    m=arms['plan']
    myopic=arms['myopic']
    n=m%2==1
    v=m>=2
    sn=event_n(b,n)
    sv=after_v(b,v)
    predicted=np.zeros(len(b.i))
    chosen=o>0
    predicted[chosen]=c.tables.one[b.i[chosen],o[chosen]-1]+prices[o[chosen]-1]
    for first,symbol in [(1,sn),(2,sv)]:
        both=(o==first)&(m==3)
        predicted[both]+=c.tables.later[first][b.i[both],symbol[both]]+prices[2-first]
    # Scoring only. The first- and second-stage incremental utilities telescope.
    y=score(ds,arms)
    gain=(y['plan']-y['stop'])
    print(ds,'est s',round(cost(m),2),'changes vs myopic',sum(m!=myopic),
          'pred/actual',round(predicted.mean(),5),round(gain.mean(),5))
    for k in ('plan','full','myopic','simple'):
        d=y[k]-y['stop']
        print(k,'fix,break',(d>0).sum(),(d<0).sum(),'imgs',(d>0).any(1).sum(),(d<0).any(1).sum())
    for name,ids in [('N',n&~v),('V',v&~n),('both',n&v)]:
        if ids.any():
            print(name,ids.sum(),round(predicted[ids].mean(),5),round(gain[ids].mean(),5))

if __name__=='__main__':
    for ds in sets:
        diagnose(ds)
