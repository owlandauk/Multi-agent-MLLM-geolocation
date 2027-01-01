from cross_eval import *
def variants(b):
    i,D,a=b.i,b.D,b.a
    d=D[i,a][:,:6];gd=D[:,6,:6];ag=D[i,a,6];city=b.city
    s=scores(b)[i,b.v.astype(int)]
    prior=b.prior[i,b.v.astype(int)]
    base=.01*(prior-4*city)
    val=s-base
    def loss(r):return np.maximum(0,(d[:,3:]<=r).sum(1)-(gd[:,3:]<=r).sum(1))/((d[:,3:]<1e5).sum(1)+1)
    escape=(ag>2500)*loss(2500)
    intrinsic=val/(1-escape)
    common=((d[:,3:]<=2500).sum(1)>=2)&((d[:,:3]<=2500).sum(1)>=2)
    high=(ag>1500)&common
    vg=D[:,6,7];av=D[i,a,7]
    strong=b.v&b.specific
    alt={'base':s,'rule':b.rule[i,b.v.astype(int)]}
    for k,e in dict(joint=np.where(high,loss(2500),escape),
            cut=(ag>1500)*loss(2500),either=(ag>1500)*loss(1500),
            blend=np.maximum(escape,.5*high*loss(2500)),
            pivot=np.where(ag>1500,.5*(loss(2500)+loss(750)),0.),
            independent=np.where(ag>1500,(loss(2500)>0)*.75,0.),
            switch=np.maximum(escape,(ag>750)*loss(2500)),
            smooth=np.where(ag>750,loss(2500)*np.minimum(ag/2500,1.),0.)).items():
        alt[k]=intrinsic*(1-e)+base
    for k,z in dict(confirm=strong&(vg<=750),clash=strong&(vg>750),trust=strong&(av<=750),
             distant=(ag>750)&(ag<=2500),near=ag<750,noncity=~b.city,weak=(d<=200).sum(1)==1,
             consensus=(d<=2500).sum(1)>=5).items():
        alt[k]=val*(1.-.25*z)+base
    for key in ('pivot','joint','either'):
        for name,f in [('fine',ag<750),('wide',ag<1500),('weak',strong&(vg>750))]:
            alt[key+name]=(alt[key]-base)*(1-.25*f)+base
    h=b.hit[i,decisions(b)]
    return {k:(h[2*b.v+pick(b,r,b.pool,b.limit),i]-b.med).sum(0) for k,r in alt.items()}
if __name__=='__main__':
    data=[[variants(load(ds,c)) for c in COMB] for ds in [DS[1],DS[0],DS[2]]]
    for k in data[0][0]:
        mat=np.array([[v[k] for v in group] for group in data])
        diff=np.array([[v[k]-v['rule'] for v in group] for group in data])
        print(k,'wins',(diff.sum(2)>0).sum(1),'net',diff.sum(2).mean(1).round(1),'Y4k 2500',mat[0,:,4].min(), round(mat[0,:,4].mean(),1))
