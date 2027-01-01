"""Estimate terminal transitions on already paid V trials. N is hidden."""
from plan29 import *
from scenarios14 import groups
from retrieve31 import nearest31,features31
def pilot32(b,words,base,after):
    pilot=first_wave(b);i=b.i[pilot]
    x=np.where(base[pilot]>=14,base[pilot]-14,base[pilot])
    y=np.where(after[pilot]>=14,after[pilot]-14,after[pilot])
    gap=b.D[i,x,y]
    direct=b.D[i,x,:6];new=b.D[i,y,:6]
    v=b.D[i,y,7]
    h=b.H[i,y]-b.H[i,x]
    t=b.text[i,7]&b.spec[i,7]
    inc=sum((new<=r).mean(1)-(direct<=r).mean(1) for r in (200,750,2500))
    near=(v<25)&t
    y0=np.column_stack([gap>1,gap>25,gap>200,gap>750,gap>2500,near,near&(gap>25),
                        t&(gap<=200),h,inc,(gap>200)&(inc<0),(gap>200)&(inc>=0)])
    empty=np.zeros_like(pilot)
    mat=features31(b,visible(b,empty,empty),words)
    near,sim=nearest31(mat,pilot)
    bank=np.zeros((len(pilot),y0.shape[1]))
    bank[pilot]=y0
    wt=sim**4
    mean=(wt[:,None]@bank[near])[:,0]
    return (mean-wt.sum(1,keepdims=True)*y0.mean(0))/(wt.sum(1,keepdims=True)+8)
def create():
    folder=DATA/'potential32';folder.mkdir(exist_ok=True)
    for j,(b,words,t,p,q,now,n,simple,h) in enumerate(setup29()):
        x=pilot32(b,words,t[0],t[2])
        np.savez_compressed(folder/f'{j}.npz',x=x,t=t,h=h,q=q,now=now,n=n,simple=simple,p=p,tie=b.tie,model=ver28())
def compact32():
    ver=ver28()
    source=cohort7('original')
    from groups12 import slice12
    sequence=[cohort7(ds) for ds in DEV]+[slice12(source,idx) for idx in groups()]
    for j,b in enumerate(sequence):
        with np.load(DATA/'potential32'/f'{j}.npz') as raw:
            assert np.array_equal(b.tie,raw['tie']) and str(raw['model'])==ver
            yield b,raw['x'],raw['t'],raw['p'],raw['q'],raw['now'],raw['n'],raw['simple'],raw['h']
def controls32(b,x,p,q,now,n):
    for j in range(x.shape[1]):
        for step in [.05,.2,-.05,-.2]:
            yield (j,step),q+step*x[:,j],now+step*x[:,j],n
def test32(fn):
    import plan29
    plan29.setup29=compact32
    return assess29(fn)
if __name__=='__main__':
    if 'prep' in sys.argv:create()
    test32(controls32)
