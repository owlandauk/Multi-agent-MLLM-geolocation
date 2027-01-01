"""Diagnostic only. Stratify by seven initial responses before scoring fixed branches."""
from stability43 import scoring_table
from final43 import source,sets,initial,np

def probe(ds):
    b=source(ds)[0]
    x=initial(b)
    d=x.D[x.i,x.a,:7]
    n=(d[:,:6]<=200).sum(1)
    groups={'concur':(n>=5)&(d[:,6]<=200),'split':(n<=3)&(d[:,6]>200)}
    groups['other']=~(groups['concur']|groups['split'])
    h=scoring_table(ds)
    print(ds,'n,miss200,any recoverable, N fix/break, V fix/break, pair-only, all scales net N/V/both')
    for key,sel in groups.items():
        a=h[:,sel,2].astype(bool)
        miss=~a[0]
        print(key,sel.sum(),miss.sum(),(miss&a.any(0)).sum(),[(int((miss&v).sum()),int((a[0]&~v).sum())) for v in a[1:3]],
              (miss&~a[1]&~a[2]&a[3]).sum(),(h[1:,sel]-h[0,sel]).sum((1,2)),flush=True)
if __name__=='__main__':
    for ds in sets:probe(ds)
