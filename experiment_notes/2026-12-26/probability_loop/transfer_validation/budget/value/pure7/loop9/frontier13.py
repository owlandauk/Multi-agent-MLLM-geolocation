from cover13 import *
def frontier(s,k,radii):
    i,D,a=s.i,s.D,s.a
    ok=s.ok.copy();ok[:,7]&=s.spec[:,7]
    near=D[i,k]
    freq=popularity(s.cc)
    valid=ok.copy()
    valid[:,6:]&=s.spec[:,6:]
    for r in radii:
        covered=(near<=r)&ok
        valid&=~(covered[:,None]&(D>r)).any(2)
    return valid
def test(ds):
    b,s,k,t=current(ds)
    i,D,a=s.i,s.D,s.a
    out={}
    for variant in ['base','specific','weighted']:
        r=trust(s,True,True,variant)
        for radii in [(2500,),(750,2500),(200,750,2500)]:
            safe=frontier(s,k,radii)
            j=np.where(safe,r,-1.e8).argmax(1)
            val=r[i,j]-r[i,k];gap=D[i,k,j]
            diff=b.hit[i,j]-b.hit[i,k]
            valid=safe[i,j]&(gap>200)
            for label,w in [('any',i>=0),('near',gap<=2500),('far',gap>2500),('unknown',~s.text[i,k])]:
                for cut in [0,.25,.5]:
                    out[(variant,len(radii),label,cut)]=diff[valid&w&(val>cut)].sum(0)
    return out
if __name__=='__main__':
    data=[test(ds) for ds in DEV]
    y={k:np.stack([r[k] for r in data]) for k in data[0]}
    for k,v in sorted(y.items(),key=lambda kv:-kv[1].sum()):
        if v.sum()>=5 and v.sum(1).min()>=-2:print(k,v.ravel())
