from inspect13 import *
def endpoint(s,k):
    i,D,a=s.i,s.D,s.a
    ok=s.ok.copy();ok[:,7]&=s.spec[:,7]
    near=D[i,k]
    freq=popularity(s.cc)[i,k]
    f={'spec':s.spec[i,k], 'text':s.text[i,k],'street':(k==7)&s.street,
       'rare':freq<.02,'common':freq>.15,'vprior':s.H[i,k]>0,'likely':s.H[i,k]>.6,'name':k>=9,'geo':k==6}
    for r in [200,750,2500]:
        w=(near<=r)&ok
        support=w[:,:6].sum(1)
        n=w[:,9:].sum(1)
        for tag,test in [('A',near[i,a]<=r),('G',w[:,6]),('V',w[:,7]),('one',support>0),('two',support>=2),
                         ('high',support>=4),('names',n>=3),('multiple',n>=2),('zero',n==0),('any',w[:,:8].any(1)),
                         ('vague',s.v&~s.spec[:,7]&(near[:,7]<=r)),('H',((near<=r)*s.H).max(1)>.6)]:
            f[tag+str(r)]=test
    return f
def inspect(ds):
    b,s,k,t=current(ds)
    i,D,a=s.i,s.D,s.a
    out={}
    end=endpoint(s,k)
    for tag,j in [('n',t[2*s.v,i]),('v',t[s.n.astype(int),i])]:
        alt=endpoint(s,j)
        gap=D[i,j,k]
        delta=b.hit[i,j]-b.hit[i,k]
        for band,gate in [('far',gap>2500),('mid',(gap>200)&(gap<=2500)),('near',(gap>25)&(gap<=200))]:
            for label,x in end.items():
                y=alt[label]
                for mark,w in [('old',y&~x),('new',x&~y),('none',~x&~y),('both',x&y)]:
                    out[(tag,band,label,mark)]=delta[gate&w].sum(0)
    return out
if __name__=='__main__':
    data=[inspect(ds) for ds in DEV]
    y={k:np.stack([r[k] for r in data]) for k in data[0]}
    for k,v in sorted(y.items(),key=lambda kv:-kv[1].sum()):
        if v.sum()>=8 and v.sum(1).min()>=-2:print(k,v.ravel())
