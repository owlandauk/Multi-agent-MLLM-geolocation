"""Post-hoc mutually exclusive attribution of paid 200 km misses."""
from collision47 import *
def analyze(ds):
    s,x,old=base(ds,solve(ds,plan(ds)))
    r=s.r
    y=hits(ds,old)[:,2].astype(bool)
    gt=load(ds)[0].gt
    hit=geo(s.q,gt[:,None])<=200
    caught=y.copy()
    print(ds,'miss',sum(~y),'reachable',sum(hit.any(1)&~y))
    for k,j in [('V',[8]),('G',[7]),('N',range(10,15)),('direct',range(1,7)),('lex',range(15,22)),('alt',range(22,s.q.shape[1])),('base',[0])]:
        fix=hit[:,j].any(1)&~caught
        caught|=fix
        print(k,fix.sum(),end=' ')
    print()
    # Which actions can physically recover hits in the closest alternative?
    d=geo(s.q,old[:,None])
    gap=np.where(hit,d,np.inf).min(1)
    print('distance',np.histogram(gap[~y&hit.any(1)],[0,25,200,400,750,2500,22000])[0])
    step=0
    for radius in (25,200):
        family=np.stack([((s.d[:,:,sl]<=radius)&(s.raw[:,None,sl]>0)).any(2) for sl in s.fam],2)
        n=family.sum(2)
        support=np.where(hit,n,-1).max(1)
        print(radius,'best correct support',np.bincount(support[~y&hit.any(1)],minlength=4))
    print(flush=True)
if __name__=='__main__':
    for ds in ('disjoint','im2gps3k','yfcc4k','complete'):analyze(ds)
