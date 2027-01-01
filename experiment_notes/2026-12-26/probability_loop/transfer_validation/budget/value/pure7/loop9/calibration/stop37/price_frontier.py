"""Sensitivity to an actual stopping price with only V37 as the upper bound."""
from blend_bellman import *
def frontier(ds):
    b=source(ds)[0]
    w=hybrid_world(ds)
    for price in [.007,.014,.021,.028,.035]:
        prices=np.array([4.412/14.1054,1.])*price
        c=combined(ds,w,prices,.5,.5,.5)
        arms,o=run(ds,c,b.vlim/len(b.i),price,True,chunk=256)
        y=score(ds,arms)
        m=arms['plan']
        yield price,budget(m),cost(m),np.stack([(y['plan']-y[k]).sum(0) for k in ('myopic','simple','tight','eight','full')])
if __name__=='__main__':
    for ds in sets:
        print(ds)
        for price,cap,total,d in frontier(ds):
            print(price,cap,round(total,1),d.sum(1),'min8',min(d[3]),flush=True)

def stopping_test(ds,price=.014):
    from stability_bellman import bootstrap
    w=hybrid_world(ds)
    b=source(ds)[0]
    prices=np.array([4.412/14.1054,1.])*price
    c=combined(ds,w,prices,.5,.5,.5)
    arms,o=run(ds,c,b.vlim/len(b.i),price,True,chunk=256)
    y=score(ds,arms)
    keys=('five','eight','myopic','simple','tight','full')
    d=bootstrap(y,b.group,keys)
    earlier=evaluation2(ds)[3]['full']
    print(ds,'saving',round(100*(1-cost(arms['plan'])/cost(earlier)),2),
          'dual',np.mean((d[:,:2]>0).all((1,2))),'joint',np.mean((d>0).all(2),0).round(3),
          'net win',np.mean(d.sum(2)>0,0).round(3))
    print('vs myopic/simple/full',*[(y['plan']-y[k]).sum(0) for k in ('myopic','simple','full')])
    values=[]
    for seed in range(12):
        c=combined(ds,w,prices,.5,.5,.5,seed)
        arms,o=run(ds,c,b.vlim/len(b.i),price,True,chunk=256)
        y=score(ds,arms)
        values.append([(y['plan']-y[k]).sum() for k in keys[2:]])
    print('pilot net wins',np.sum(np.array(values)>0,0),'mean',np.mean(values,0).round(2),flush=True)
