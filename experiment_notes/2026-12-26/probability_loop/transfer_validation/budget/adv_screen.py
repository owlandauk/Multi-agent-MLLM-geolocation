from adv_data import *
from adv_model import model
def feat(b,j):
    D=b.D[:,:8,:8].copy()
    D[~j,7,:]=1e6
    D[~j,:,7]=1e6
    return D,b.a,b.city,b.specific&j,b.street&j,b.prior[b.i,j.astype(int)]
def candidates(b):
    val=model(*feat(b,b.v))
    assert np.allclose(val['pivot'],b.pivot[b.i,b.v.astype(int)])
    p=val['pivot']
    res=dict(rule=b.rule[b.i,b.v.astype(int)],**val)
    for name in ['spread','impact','diverse','low','high','even','payoff','noise','evsi']:
        for power in [.5,1.,2.]:
            scale=power*(.2 if name in ('spread','impact','diverse') else 1.)
            res[name+str(power)]=p+scale*val[name]
    return res
def scan(b):
    out={}
    for name,k in candidates(b).items():
        x=pick(b,k,b.pool,b.limit)
        out[name]=(b.delta[x]).sum(0)
    return out
if __name__=='__main__':
    data=[[scan(prepare(ds,c)) for c in COMB] for ds in [DS[1],DS[0],DS[2]]]
    for key in data[0][0]:
        mat=np.array([[v[key]-v['neutral'] for v in group] for group in data])
        print(key,mat.sum(2).mean(1).round(1),(mat.sum(2)>0).sum(1),mat[0].mean(0).round(1))
