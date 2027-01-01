"""Restrict before allocating either V or X. Exclude all previously seen photographer hashes."""
from additional26 import *
from rel_boot import rep

def unseen():
    cross_base.DIR=extra
    dev=np.load(DIR/'yfcc26k_authors.npz')['tie']
    old=np.load(DIR/'yfcc26k_cross345.npz')['group']
    runs=[]
    for c in COMB:
        b=cross_base.load(ds,c)
        keep=np.isin(b.tie,dev)&~np.isin(b.group,old)
        assert not np.intersect1d(b.group[keep],b.group[~keep]).size
        assert np.all(keep==mask) if runs else True
        mask=keep
        for key in ('D','hit','a','tie','group','q','eligible','ref','med','city','prior','rule','sensor','specific','street'):
            setattr(b,key,getattr(b,key)[mask])
        b.idx=b.idx[:,mask]
        b.vquota,b.xquota=[round(k*mask.sum()/21423) for k in (19281,12796)]
        b.i=np.arange(mask.sum())
        b.tieid=np.argsort(np.argsort(b.tie))
        b.v=pick(b,b.q,np.ones(len(b.i),bool),b.vquota)
        b.allow=b.eligible[b.i,b.v.astype(int)]
        b.pool=pick(b,b.prior,b.allow,b.xquota)
        b.limit=round(b.xquota*.45)
        d,v=checkpoint(b,ds+'_newauthors',c)
        runs.append(d)
    row=summarize(np.mean(runs,axis=0),v)
    row.update(n=len(b.i),X=b.limit,V=int(b.vquota),allpositive=int((np.array(runs)[:,0,0].min(1)>0).sum()))
    (extra/'unseen.json').write_text(json.dumps(row))
    print(row['n'],row['X'],row['q5'],row['win5'],row['neutral']['pp'])

if __name__=='__main__':unseen()
