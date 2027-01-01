from adv_screen import *
from adv_model import routes
from cross_subset import subset
def plans(b):
    n=len(b.i)
    v=[routes(*feat(b,np.full(n,j,bool))) for j in (0,1)]
    return dict(rule=b.rule,**{k:np.column_stack([z[k] for z in v]) for k in v[0]})
def scan3(ds,c):
    b=prepare(ds,c)
    v=routes(*feat(b,b.v))
    out={}
    for name,k in dict(rule=b.rule,**v).items():
        x=pick(b,k,b.pool,b.limit)
        y=b.base+b.delta*x[:,None]
        out[name]=(y-b.med).sum(0)
    return out
if __name__=='__main__':
    data=[[scan3(ds,c) for c in COMB] for ds in [DS[1],DS[0],DS[2]]]
    for key in data[0][0]:
        mat=np.array([[v[key]-v['neutral'] for v in group] for group in data])
        co=np.array([v[key][-1] for v in data[0]])
        print(key,mat.sum(2).mean(1).round(1),(mat.sum(2)>0).sum(1),mat[0].mean(0).round(1),co.min(),co.mean())
