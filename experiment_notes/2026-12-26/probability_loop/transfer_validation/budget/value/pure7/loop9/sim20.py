from sensitivity20 import *
def gen(b,p,u,q,now,n):
    if len(b.i)>5000:tag='original'
    elif len(b.i)>2400:tag='im2gps3k' if len(b.i)<3100 else 'yfcc4k'
    else:
        tag=next(str(j) for j in range(10) if np.array_equal(np.load(DATA/'jack20'/f'{j}.npz')['tie'],b.tie))
    with np.load(DATA/'jack20'/(tag+'.npz')) as z:
        assert np.array_equal(z['tie'],b.tie)
        x=z['x']
    out={'base':(q,now,n)}
    for j in range(x.shape[1]):
        d=x[:,j]
        for amp in [.025,.05,-.025]:
            w=amp*d
            out[(j,'first',amp)]=q+w,now+w,n
            out[(j,'second',amp)]=q,now,n+w[:,None]
            out[(j,'forward',amp)]=now+(q-now)*(1-amp*10*d),now,n
    return out
if __name__=='__main__':
    from paired16 import evaluate16,summary16
    summary16(evaluate16(gen))
