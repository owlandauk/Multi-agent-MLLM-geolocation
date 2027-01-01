"""Correlated-evidence tests. Only simulate changes on development images."""
from locked15 import *
from locked13 import revise_table
from groups12 import slice12
from scenarios14 import groups
from functools import lru_cache

@lru_cache(maxsize=3)
def development(name):
    b=cohort7(name)
    if name=='original':
        p,u,_=forecast(name);q,_,n=route12(b,updated(b,p),u)
        m=routes(b,q,n)
        t=revise_table(b,restore(b,table(name)))
    else:
        with np.load(F13/name/'arms.npz') as z:
            assert str(z['model'])==ver13()
            m=routes(b,z['q111'],z['n111'])
            t=z['t111']
    s=visible(b,m>=2,m%2==1)
    return b,s,t[m,b.i],t

def bygroup(name,ds):
    if name!='original':return ds.sum(0)[None]
    return np.stack([ds[idx].sum(0) for idx in groups()])

def quality(name,candidates,b,s,k):
    inputs=lookup15(name,b)
    idx=refine(b,s,k,inputs)
    hits=scoring(name).hit
    old=hits[s.i,idx]
    lut=np.tile(np.arange(14),(len(s.i),1))
    for col in range(6):lut[:,col]=refine(b,s,np.full(len(s.i),col),inputs)
    assert np.array_equal(lut[s.i,k],idx)
    out={}
    for tag,j in candidates.items():
        moved=j!=k
        # The geocoder decision depends only on the proposed coordinate.
        if not moved.any():out[tag]=bygroup(name,old-old);continue
        refined=lut[s.i,j]
        diff=hits[b.i,refined]-old
        out[tag]=bygroup(name,diff)
    return out

def duplicates(s,names):
    D=s.D
    ok=s.ok.copy();ok[:,7]&=s.spec[:,7]
    word=(names[:,:,None]==names[:,None,:])&(names[:,:,None]!='')
    same=(s.cc[:,:,None]==s.cc[:,None,:])&(s.cc[:,:,None]!=0)
    local=(D<25)
    ids=np.arange(14)
    direct=(ids<6)
    within=direct[:,None]==direct[None,:]
    exists=ok[:,:,None]&ok[:,None,:]
    for tag,pairs in [('identical',D<.1),('local',local),('same_name',word&same),('either',local|(word&same)),
                      ('distinct',local&~word)]:
        cluster=pairs&exists&~np.eye(14,dtype=bool)
        for family,select in [('within',within),('cross',~within),('joint',True)]:
            count=(cluster&select).sum(2)
            yield tag,family,count

def test(name):
    b,s,k,t=development(name)
    a=geoinfo(name)
    names=np.where(s.ok,a.named,'')
    finish,m,f,mat,z,old=terms(s)
    i,D,a=s.i,s.D,s.a
    out={}
    for tag,family,count in duplicates(s,names):
        # Effective contribution of a correlated observation (design effect).
        for channel,w in [('all',1),('geo',np.arange(14)>=6),('raw',np.arange(14)<6)]:
            mass=1/(1+.5*count*w)
            delta=(mat*(mass[:,None]-1)).sum(2)
            end=finish(f+delta,m+.5*delta)
            for label,gate in [('far',D[i,k,end]>2500),('regional',(D[i,k,end]>200)&(D[i,k,end]<=2500))]:
                use=gate&(D[i,old,end]>200)
                out[tag,family,channel,label]=np.where(use,end,k)
    return quality(name,out,b,s,k)

def inspect(fn):
    data=[fn(ds) for ds in DEV]
    rows=[]
    for tag in data[0]:
        allrows=np.concatenate([d[tag] for d in data])
        main=np.vstack([d[tag].sum(0) for d in data])
        wins=(allrows[2:].sum(1)>0).sum()
        if main.sum()>=4 and main.sum(1).min()>=-2:rows.append((wins,main.sum(),str(tag),main.sum(1),main[2]))
    for row in sorted(rows,key=lambda a:(a[0],a[1]),reverse=True)[:8]:print(*row)
    print('qualifying',len(rows))
if __name__=='__main__':inspect(test)
