"""Sensitivity of the marginal value of lookahead to acquisition order."""
from allocations import *
if __name__=='__main__':
    for ds in sets:
        w=hybrid_world(ds)
        for price in [.003,.007]:
            rows=[]
            for j in [None,*range(12)]:
                a,o=schedule(ds,w,price=price,seed=j)
                y=score(ds,a)
                rows.append([(y[k]-y[alt]).sum(0) for k,alt in [('plan','myopic'),('1-2','1-1'),('2-2','2-1'),('1-2','simple'),('1-2','tight'),('1-2','eight')]])
            z=np.array(rows)
            print(ds,price,'avg',z[1:].sum(2).mean(0).round(1),'reps',(z[1:].sum(2)>0).sum(0),'N first',z[0,1], 'simple',z[0,3],flush=True)
