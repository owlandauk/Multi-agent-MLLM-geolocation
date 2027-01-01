from neighborhood import *
def local(b,s,k):
    i,D,a=s.i,s.D,s.a
    ok=layers(s)[4]
    x=D[i,k]
    out={}
    for mode,weight in [('all',ok*1.),('direct',ok*(np.arange(14)<6)),('balanced',ok*(1-popularity(s.cc)))]:
        def score(r):return ((D<=r)*weight[:,None]).sum(2)
        clear=score(25);medium=score(200);wide=score(750)
        for tag,w in [('count',medium),('guard',medium+clear),('sum',medium+wide+clear)]:
            rank=w+.1*(1/(1+(D/200)**2)*weight[:,None]).sum(2)
            for name,scope in [('local',ok),('direct',ok&(np.arange(14)<6)),('center',ok&(np.arange(14)==a[:,None]))]:
                good=scope&(x<=200)&(x>25)&(medium>medium[i,k,None])&(w>w[i,k,None])
                j=np.where(good,rank,-1e9).argmax(1)
                for label,gate in [('coarse',~s.spec[:,7]),('uncertain',(~s.spec[:,7])|(x[:,7]>200)),('absent',~s.text[:,7])]:
                    out[mode,tag,name,label]=np.where(good[i,j]&gate,j,k)
    return out
if __name__=='__main__':
    y=assay21(local)
    for k,v in y.items():
        a=np.vstack([v[:2],v[2:].sum(0)])
        if a[2,2]>=15 and a[:,2].min()>=0 and a[2,:2].sum()>=-5:print(k,a.ravel())
