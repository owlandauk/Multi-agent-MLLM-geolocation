from idf13 import *
def correction13(b,s):
    i,D,a=s.i,s.D,s.a
    x=density(b,s)
    pop=x/(len(i)*6)
    # Empirical frequency of the literal pair among samples in the neighborhood.
    local=density(b,s,100)
    frac=(x+1)/(local+5)
    valid=s.ok
    text=s.text
    atzero=np.nan_to_num(np.abs(np.where(valid[:,:,None],b.P,np.nan)).sum(2),nan=999)<1e-6
    disagreement=~s.text
    rare=(x<=1)&valid
    common=pop>.005
    return {'absent':~text,'zero':atzero,'rare':rare,'common':common,'frequent':frac>.8,
            'known':(x>5)&text,'generic':common&~text,'regular':common&text,
            'explicit':rare&text,'possible':rare&~text}
def compare13(ds):
    b,s,k,t=current(ds)
    i,D,a=s.i,s.D,s.a
    meta=correction13(b,s)
    v=(k<6)
    out={}
    for tag,c,valid in [('g',i*0+6,s.spec[:,6]),('v',i*0+7,s.spec[:,7]),('d',a,s.ok[i,a])]:
        gap=D[i,k,c]
        delta=b.hit[i,c]-b.hit[i,k]
        for label,flag in meta.items():
            for dist,gate in [('local',gap<=200),('mid',(gap>200)&(gap<=750)),('region',(gap>750)&(gap<=2500)),('far',gap>2500)]:
                use=v&valid&flag[i,k]&gate
                out[(tag,label,dist)]=delta[use].sum(0)
    return out
if __name__=='__main__':
    data=[compare13(ds) for ds in DEV]
    y={k:np.stack([r[k] for r in data]) for k in data[0]}
    for k,v in sorted(y.items(),key=lambda kv:-kv[1].sum()):
        if v.sum()>=5:print(k,v.ravel())
