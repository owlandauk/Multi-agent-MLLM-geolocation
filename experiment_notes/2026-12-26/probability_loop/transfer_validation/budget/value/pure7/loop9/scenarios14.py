"""Small-group experiments with fresh conditional probabilities and no label access in planning."""
from locked13 import *
from groups12 import slice12

def groups(seed=20261230):
    b=cohort7('original')
    rng=np.random.default_rng(seed)
    a,inv=np.unique(b.group,return_inverse=True)
    for ids in np.array_split(rng.permutation(len(a)),10):yield np.flatnonzero(np.isin(inv,ids))
def prepare():
    b=cohort7('original')
    p,u,_=forecast('original')
    dest=DATA/'scenarios14'
    dest.mkdir(exist_ok=True)
    for j,idx in enumerate(groups()):
        x=slice12(b,idx)
        post=updated(x,p[idx])
        t=np.stack([final(x,visible(x,np.full(len(idx),v,bool),np.full(len(idx),n,bool))) for v,n in product([False,True],repeat=2)])
        t=revise_table(x,restore(x,t))
        np.savez_compressed(dest/f'{j}.npz',idx=idx,t=t,model=ver13(),post=post)
def cases():
    for name in DEV:
        b=cohort7(name)
        p,u,_=forecast(name)
        if name!='original':
            with np.load(F13/name/'arms.npz') as z:t=z['t111']
            yield name,b,updated(b,p),u,t
        else:
            t=revise_table(b,restore(b,table(name)))
            yield name,b,updated(b,p),u,t
            for j,idx in enumerate(groups()):
                with np.load(DATA/'scenarios14'/f'{j}.npz') as z:
                    assert str(z['model'])==ver13() and np.array_equal(idx,z['idx'])
                    yield str(j),slice12(b,idx),z['post'],u[idx],z['t']
def scenario_score(generator):
    store=[]
    for name,b,p,u,t in cases():
        q,now,n=route12(b,p,u)
        old=b.hit[b.i,simulate(b,t,q,n)]
        columns={}
        for tag,(a,c,s) in generator(b,p,u,q,now,n).items():
            full=b.hit[b.i,simulate(b,t,a,s)]
            one=b.hit[b.i,simulate(b,t,c,s)]
            columns[tag]=np.r_[(full-old).sum(0),(full-one).sum()]
        store.append(columns)
    return {k:np.stack([r[k] for r in store]) for k in store[0]}

def show(scores):
    ranked=[]
    for tag,v in scores.items():
        main=v[:3,:5].sum(1)
        bell=v[:3,5]
        grouped=v[3:,5]
        paired=v[3:,:5].sum(1)
        wins=(grouped>0).sum()
        if bell.min()<0 or main.min()<-3:continue
        ranked.append((wins,grouped.sum(),str(tag),main,bell,paired.sum(),v[3:,4].sum()))
    for r in sorted(ranked,key=lambda a:(a[0],a[1]),reverse=True)[:12]:print(*r)
if __name__=='__main__':prepare()
