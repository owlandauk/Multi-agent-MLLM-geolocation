"""Diagnostic outcomes conditional on actually acquired 32B responses. No tuning."""
from additional26 import full,extra,cross_base,COMB,DIR,matched,revised,pick,np
from rel_boot import channels,feat

def diagnose(ds,folder):
    cross_base.DIR=folder
    summaries=[]
    for c in COMB:
        b=cross_base.load(ds,c)
        score=channels(*feat(b,b.v))['gain_inactive']
        use=pick(b,score,b.pool,b.limit)
        assert use.sum()==b.limit
        i=b.i
        choices=revised(b)
        s=choices[2*b.v,i]
        k=choices[2*b.v+1,i]
        stop=b.hit[i,s,-1]
        proposed=b.hit[:,8,-1]-stop
        actual=b.hit[i,k,-1]-stop
        # A long-distance reversal with a valid verifier and valid stop.
        moved=use&(b.D[i,s,8]>2500)&(b.D[i,s,8]<1e5)
        family7=(b.D[:,8,:3]<=200).any(1)
        family3=(b.D[:,8,3:6]<=200).any(1)
        state=family7*1+family3*2
        bins=[]
        for j in range(4):
            m=(state==j)&moved
            bins.append([m.sum(),(proposed[m]>0).sum(),(proposed[m]<0).sum(),
                         (actual[m]>0).sum(),(actual[m]<0).sum()])
        summaries.append(bins)
    print(ds,folder.name,np.mean(summaries,axis=0).round(1),flush=True)

if __name__=='__main__':
    diagnose('yfcc4k',DIR)
    diagnose('yfcc26k',full)
    diagnose('yfcc26k',extra)
