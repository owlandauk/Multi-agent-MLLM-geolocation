from adv_screen import *
def additional(b,val):
    D,a,i=b.D,b.a,b.i
    p=val['pivot']
    d=D[i,a,:6]
    ag=D[i,a,6]
    ones=(d<=200).sum(1)
    family=(d[:,3:]<=200).sum(1)
    bg=D[:,0,6]
    av=D[i,a,7]
    strong=b.v&b.specific
    out={}
    masks=dict(
        independent=((d[:,:3]<=200).sum(1)>0)&(family>0),
        weak=ones<=1,
        confirmed=strong&(D[:,6,7]<=200),
        echo=bg<=200, close=ag<=500,
        agree=(D[:,6,3:6]<=750).any(1), conflict=strong&(av>750)&(D[:,6,7]>750),
        street=b.v&b.street, hier=strong,
        precise=b.city, repeated=ones>=4,
        align=ag<=2500, regional=(ag>500)&(ag<=2500), shared=(D[:,6,:3]<=200).any(1),
        long=(d<=2500).sum(1)>=4, reconfirm=(d[:,3:]<=2500).sum(1)>=2,
        inter=((d[:,:3]<=750).any(1)&(d[:,3:]<=750).any(1)),
        quota=((d[:,:3]<=200).sum(1)==3)|(family==3),
        isolated=(D[:,6,:6]<=200).sum(1)==0)
    for k,m in masks.items():
        out[k]=p+np.where(m,val['payoff']*2,val['low'])
        out[k+'-']=p+np.where(~m,val['payoff']*2,val['low'])
        out[k+'!']=p*(1.-.33*m)
        out[k+'+']=p*(1.-.33*~m)
    return out
def scan2(ds,c):
    b=prepare(ds,c)
    cand=candidates(b)
    r=additional(b,cand)
    out={}
    for name,k in dict(**r,neutral=cand['neutral'],pivot=cand['pivot']).items():
        x=pick(b,k,b.pool,b.limit)
        out[name]=(b.delta[x]).sum(0)
    return out
if __name__=='__main__':
    data=[[scan2(ds,c) for c in COMB] for ds in [DS[1],DS[0],DS[2]]]
    for key in data[0][0]:
        mat=np.array([[v[key]-v['neutral'] for v in group] for group in data])
        means=mat.sum(2).mean(1)
        if means[0]>7 or (means.min()>3 and means[0]>=5):
            print(key,means.round(1),(mat.sum(2)>0).sum(1),mat[0].mean(0).round(1))
