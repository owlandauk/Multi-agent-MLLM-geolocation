"""Variable thresholds with a shadow cost on scarce name-query capacity."""
from blend_bellman import *
def experiment(ds,w,n_price,v_price=.014,seed=None):
    b=source(ds)[0]
    prices=np.array([n_price,v_price])
    c=combined(ds,w,prices,.5,.5,.5,seed)
    arms,o=run(ds,c,b.vlim/len(b.i),v_price,True,chunk=256)
    return arms,score(ds,arms)

if __name__=='__main__':
    for ds in sets:
        w=hybrid_world(ds)
        for np_ in [.02,.03,.04,.05]:
            a,y=experiment(ds,w,np_)
            print(ds,np_,budget(a['plan']),*[ (y['plan']-y[k]).sum(0) for k in ('myopic','simple')], 'min8',min((y['plan']-y['eight']).sum(0)),flush=True)
