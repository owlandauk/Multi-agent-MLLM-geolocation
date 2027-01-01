"""Measure Monte Carlo error of the difference of two joint-win rates."""
from locked37 import *
def independent_draws(ds,reps=20000):
    b=scoring37(ds)
    old=boot.load7
    try:
        boot.load7=scoring37
        boot.DEST=F37
        keys,draw,pack=boot.study(ds)
        assert str(pack['model'])==ver37()
    finally:boot.load7=old
    i,j,l,r=map(keys.index,('111','previous','five','110'))
    _,group=np.unique(b.group,return_inverse=True)
    total=group.max()+1
    rng=np.random.default_rng(2026122935)
    delta=[]
    for _ in range(reps):
        groups=np.bincount(rng.integers(total,size=total),minlength=total)[group]
        sample=draw(groups)
        win=(sample[[i,j,r]]>np.maximum(0,sample[l])+1e-9).all(1)
        delta.append(win)
    win=np.array(delta,int)
    change=win[:,0]-win[:,1]
    print('rates',win.mean(0),'diff',change.mean(),'MCSE',change.std()/np.sqrt(reps),'flips',np.bincount(change+1))
if __name__=='__main__':independent_draws('disjoint')
