from inspect13 import *
def masks(b,s,k):
    i,D,a=s.i,s.D,s.a
    x=D[i,a,6]
    support=lambda r:(D[:,:,:6]<r).sum(2)
    f=popularity(s.cc)
    city=s.spec[:,6]&s.text[:,6]
    raw=s.text[i,k]
    same=(s.cc[:,6]==s.cc[i,a])&(s.cc[:,6]>0)
    context={'all':i>=0,'coarse':~s.spec[:,7],'strong':s.spec[:,7],
             'city':city,'common':f[:,6]>.15,'rare':f[:,6]<=.15,'name':s.n,
             'miss':~raw,'generic':~s.text[:,6],'numeric':~s.text[:,:6].all(1),
             'weak':s.text[:,:6].sum(1)<=3,'verifier':((D[:,6,7]<=200)&s.spec[:,7]),
             'other':s.v&((D[:,6,7]>750)|~s.spec[:,7]),
             'country':same,'prior':s.H[:,6]>.5,'against':s.H[:,6]<s.H[i,a],
             'agree':s.text[:,7]&(D[:,6,7]<=750),'empty':~s.v,'distant':(x>2500),
             'nearby':x<750,'strong_a':support(750)[i,a]>=4,'blank':~s.text[:,7],
             'else':s.spec[:,7]&(D[:,6,7]>2500),'uncertain':s.conf[:,0]<=.6}
    return context
def compare(name):
    b,s,k,t=current(name)
    i,D,a=s.i,s.D,s.a
    f=popularity(s.cc)
    ok=s.ok.copy();ok[:,7]&=s.spec[:,7]
    near=(D[:,:,:6]<=750).sum(2)
    medium=(D[:,:,:6]<=200).sum(2)
    region=(D[:,:,:6]<=2500).sum(2)
    m=masks(b,s,k)
    out={}
    for tag,cand,origin in [('G',i*0+6,(k<6)&s.spec[:,6]),('V',i*0+7,(k<6)&s.spec[:,7]),('A',a,k==6),('direct',a,k<6),('Gback',i*0+6,(k>=9)&s.spec[:,6])]:
        gap=D[i,cand,k]
        for band,scope in [('local',(gap>25)&(gap<=200)),('mid',(gap>200)&(gap<=750)),('broad',(gap>750)&(gap<=2500)),('far',gap>2500)]:
            if tag in ['G','V'] and band=='far':continue
            delta=b.hit[i,cand]-b.hit[i,k]
            for label,gate in m.items():
                subset=scope&origin&gate&ok[i,cand]
                out[(tag,band,label)]=delta[subset].sum(0)
    return out
if __name__=='__main__':
    data=[compare(ds) for ds in DEV]
    y={k:np.stack([r[k] for r in data]) for k in data[0]}
    for k,v in sorted(y.items(),key=lambda kv:-kv[1].sum()):
        if v.sum(1).min()>=-1 and v[2].sum()>=5 and v[:,4].min()>=-2:print(k,v.ravel())
