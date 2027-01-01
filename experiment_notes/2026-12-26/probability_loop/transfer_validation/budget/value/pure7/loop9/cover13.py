from robust13 import *
def safety(s,k,j):
    i,D,a=s.i,s.D,s.a
    x=D[i,k];y=D[i,j]
    ok=s.ok.copy();ok[:,7]&=s.spec[:,7]
    near=x<=2500
    kept=y<=2500
    shifted=(x>200)&near&(y>2500)
    # Safeguard coverage throughout the range of plausible localization noise.
    freq=popularity(s.cc)
    def mass(h):return (h*ok*(1-freq)).sum(1)
    def kernel(d):return 1/(1+(d/2500)**2)
    return dict(safe=~(near&~kept&ok).any(1),uncertain=~(shifted&ok).any(1),
                balanced=mass(kept)>=mass(near),better=mass(kept)>mass(near),
                clear=mass(kernel(y))>=mass(kernel(x)),tight=D[i,k,j]<=750,
                half=D[i,k,j]<=1250,loose=D[i,k,j]<=1800,
                improve=(y[:,:6]<200).sum(1)>(x[:,:6]<200).sum(1),
                new=s.text[i,j]&~s.text[i,k],low=~s.spec[i,k],weak=~s.text[i,k],
                same=s.cc[i,k]==s.cc[i,j],direct=(x[:,:6]<200).sum(1)==0)
def probe2(ds):
    b,s,k,t=current(ds)
    i,D,a=s.i,s.D,s.a
    alts={'A':a,'reset':counter(b,s,[])}
    out={}
    for variant in ['base','specific']:
        r=trust(s,True,True,variant)
        for tag,j in alts.items():
            val=r[i,j]-r[i,k];gap=D[i,k,j]
            diff=b.hit[i,j]-b.hit[i,k]
            valid=s.ok[i,j]&((j!=7)|s.spec[:,7])&(gap>200)&(gap<=2500)
            for label,v in safety(s,k,j).items():
                for cut in [0,.25,.5]:
                    out[(variant,tag,label,cut)]=diff[valid&v&(val>cut)].sum(0)
    return out
if __name__=='__main__':
    data=[probe2(ds) for ds in DEV]
    y={k:np.stack([r[k] for r in data]) for k in data[0]}
    for k,v in sorted(y.items(),key=lambda kv:-kv[1].sum()):
        if v.sum()>=5 and v.sum(1).min()>=-1 and v[:,4].min()>=-2:print(k,v.ravel())
