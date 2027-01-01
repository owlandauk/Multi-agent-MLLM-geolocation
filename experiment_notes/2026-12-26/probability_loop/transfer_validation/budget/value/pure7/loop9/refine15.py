from geocode15 import *
def repair(b,s,k,a,g,h):
    i,D=s.i,s.D
    origin=b.P[i,k]
    named=(a.named[i,k]!='')&s.ok[i,k]
    near=geo(g[i,k],origin)
    support=geo(g[i,k,None],np.where(s.ok[:,:,None],b.P,np.nan))
    to_num=geo(g[i,k],h[i,k])
    same=((a.named==a.named[i,k,None])&s.ok).sum(1)
    variant={}
    for tag,gate in [('direct',(k<6)),('V',k==7),('N',k>=9),('G',k==6)]:
        for label,valid in [('any',named),('verified',named&(to_num<100)),('weak',named&~np.isfinite(to_num)),('repeated',named&(same>=2)),('rare',named&(same<2)),('supported',named&((support<200).sum(1)>=1)),('isolated',named&((support<200).sum(1)==0))]:
            for band,m in [('local',near<=25),('city',(near>25)&(near<=200)),('mid',(near>200)&(near<=750)),('far',near>750)]:
                variant[(tag,label,band)]=m&gate&valid
    return variant
def compare(name):
    b,s,k,t=current(name)
    g,h=cached(name,b,s);a=geoinfo(name)
    tests=repair(b,s,k,a,g,h)
    old=b.hit[b.i,k]
    truth=(geo(g[b.i,k],b.gt)[:,None]<=RADII)
    return {key:(truth-old)[m].sum(0) for key,m in tests.items()}
if __name__=='__main__':
    data=[compare(ds) for ds in DEV]
    y={k:np.stack([r[k] for r in data]) for k in data[0]}
    for k,v in sorted(y.items(),key=lambda kv:-kv[1].sum()):
        if v.sum()>=5 or k[1]=='any':print(k,v.ravel())
