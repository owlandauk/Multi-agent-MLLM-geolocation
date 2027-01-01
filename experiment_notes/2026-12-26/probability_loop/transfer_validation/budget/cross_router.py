from cross_base import *
from cross_model import observation_value,revise,diagnostic

def bank(b,kind='guard'):
    i,D,a=b.i,b.D,b.a
    def sup(w):return (D[i,w][:,3:6]<=2500).sum(1)
    idx=b.idx.copy()
    for j in (0,2):
        s,k=idx[j],idx[j+1]
        idx[j+1]=revise(a,s,k,D[i,s,k],D[i,a,k],sup(s),sup(k),sup(a),(D[i,a][:,:3]<=2500).sum(1),kind)
    return b.hit[i,idx]
def score(b,mode='bayes',**kw):
    if mode in ('rule','sensor','prior','mass'):return getattr(b,mode)
    i,D,a=b.i,b.D,b.a
    fn=diagnostic if mode in ("gate","smooth","soft","near","v","inside","blind","mean","flat2") else observation_value;return np.column_stack([fn(D[i,a][:,:6],D[i,a,6],b.city,
         D[i,a,7] if j else np.full(len(i),1e6),D[:,7,6] if j else np.full(len(i),1e6),
         b.specific&bool(j),D[:,6,:6],b.prior[:,j],mode,**kw) for j in (0,1)])
def calculate(b,policies,kind='guard'):
    h=bank(b,kind)
    out={}
    for mode in policies:
        x=pick(b,score(b,mode),b.pool,b.limit)
        y=h[b.v*2+x,b.i]
        out[mode]=(y-b.med).sum(0)
    return out
if __name__=='__main__':
    policies=["rule","sensor","gate","smooth","soft","near","v","inside","blind","mean","flat2"]
    for ds in [DS[1],DS[0],DS[2]]:
        vals=[calculate(load(ds,c),policies) for c in COMB if (DIR/(ds+'_cross'+c+'.npz')).exists()]
        print(ds,len(vals))
        for mode in policies:
            res=np.array([v[mode] for v in vals])
            diff=res-np.array([v['rule'] for v in vals])
            print(mode,round(diff.sum(1).mean(),2),int((diff.sum(1)>0).sum()),diff.mean(0).round(1), 'coarse', res[:,4].min(), round(res[:,4].mean(),1))
