from rel_post import *
from rel_model import channels
def run(ds,c):
    b=load(ds,c)
    cand=channels(*feat(b,b.v))
    bank=b.hit[b.i,revised(b)]
    out={}
    for name,r in cand.items():
        x=pick(b,r,b.pool,b.limit)
        out[name]=(bank[b.v*2+x,b.i]-b.med).sum(0)
    return out
if __name__=='__main__':
    data=[[run(ds,c) for c in COMB] for ds in [DS[1],DS[2],DS[0]]]
    for k in data[0][0]:
        mat=np.array([[r[k] for r in group] for group in data])
        delta=np.array([[r[k]-r['neutral'] for r in group] for group in data])
        print(k,delta.sum(2).mean(1).round(1),(delta.sum(2)>0).sum(1),mat[0,:,4].min(),delta.mean(1)[:,4].round(1))
