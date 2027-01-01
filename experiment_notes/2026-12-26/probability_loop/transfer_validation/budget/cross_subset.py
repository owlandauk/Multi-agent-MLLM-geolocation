from pivot_boot import rep,summarize
from cross_eval import *
def subset(c):
    b=load('yfcc26k',c)
    with np.load(DIR/'yfcc26k_authors.npz') as sub:
        mask=np.isin(b.tie,sub['tie'])
    n=len(mask)
    assert not np.intersect1d(b.group[mask],b.group[~mask]).size
    for key in ('D','hit','a','tie','group','q','eligible','ref','med','city','prior','rule','sensor','specific','street'):
        setattr(b,key,getattr(b,key)[mask])
    b.idx=b.idx[:,mask]
    b.vquota,b.xquota=[round(int(k)*mask.mean()) for k in (b.vquota,b.xquota)]
    b.i=np.arange(mask.sum());b.tieid=np.argsort(np.argsort(b.tie))
    b.v=pick(b,b.q,np.ones(len(b.i),bool),b.vquota)
    b.allow=b.eligible[b.i,b.v.astype(int)]
    b.pool=pick(b,b.prior,b.allow,b.xquota)
    b.limit=round(b.xquota*.45)
    return b
if __name__=='__main__':
    runs=[]; rows={}
    for c in COMB:
        b=subset(c)
        d,v=rep(b)
        runs.append(d)
        rows[c]=dict(**summarize(d,v),n=len(b.i),X=b.limit,V=int(b.vquota))
    rows['average']=summarize(np.mean(runs,axis=0),v)
    Path(__file__).with_name('pivot_yfcc26k_authors.json').write_text(json.dumps(rows,indent=1))
    print(len(b.i),b.limit,rows['average']['q5'],rows['average']['win5'])
