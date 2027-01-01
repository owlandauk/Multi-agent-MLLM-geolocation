"""Initial multimodal spatial disagreement as a prior on correction opportunity."""
from vary43 import *
from shadow42 import stack,reprice
from transfer42 import alias,adjust

def unlabelled(ds):
    b=source(ds)[0]
    x=initial(b)
    d=x.D[x.i,x.a,:7]
    near=(d[:,:6]<200).mean(1)
    maxsupport=(x.D<200).sum(2).max(1)/7
    local=(d[:,:6]<25).mean(1)
    region=(d[:,:6]<750).mean(1)
    overlap=((d>200)&(d<=400)).any(1)
    mode=(d[:,6]>200)
    ambiguous=4*near*(1-near)
    return dict(bridge=overlap*1.,split=ambiguous,conflict=mode*ambiguous,
               moderate=region-near,dispersion=1-maxsupport,local=near-local,
               remote=(1-region)*mode,echo=local**2)

def components(ds,seed=None):
    return adjust43(ds,stack(ds,seed))

def adjust43(ds,c):
    b=source(ds)[0]
    f=alias(initial(b))['swing']/2
    c=adjust(c,.01*f,[1],'N')
    c=adjust(c,-.005*f,[2],'V')
    delta=-.005*f[:,None]*np.array([-1.,-1.,-1.,-.5,.5,.5,1.,0.])
    c.tables.later[1]+=delta
    w=world42(ds)
    joint=w.law[...,0]
    posterior=joint/joint.sum(1,keepdims=True).clip(1.e-12)
    c.tables.later[2]+=np.einsum('ijk,ij->ik',posterior[w.index],delta)
    return c

def scan_routes(ds):
    c=components(ds)
    base=measure(ds,candidate(ds))[0]
    rows={}
    for tag,v in unlabelled(ds).items():
        for action in (1,2):
            for coeff in (-.005,.005):
                w=reprice(adjust(c,coeff*v,[action],tag),np.zeros(2))
                d,r=measure(ds,w)
                rows[tag,action,coeff]=np.stack([d[1]-base[1],d[2],d[3]])
    return rows

if __name__=='__main__':
    data=[scan_routes(ds) for ds in sets]
    allz={k:np.stack([r[k] for r in data]) for k in data[0]}
    for k,z in allz.items():
        if z[:3,0].sum(1).min()>=-4 or z[3,0].sum()>=4:print(k,'net',z[:,0].sum(1),'200',z[:,0,2],'my',z[:,1].sum(1),'matched',z[:,2].sum(1),'dis',z[3,0])
