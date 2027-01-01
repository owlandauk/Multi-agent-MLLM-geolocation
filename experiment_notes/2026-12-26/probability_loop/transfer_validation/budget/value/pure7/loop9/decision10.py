from fusion import *

def restore(b,t,sl=True,dst=True):
    bank=t.copy()
    i=b.i
    for v,n in [(0,1),(1,0),(1,1)]:
        s=visible(b,np.full(len(i),bool(v)),np.full(len(i),bool(n)))
        k=t[v*2+n]
        if v:
            # When a new prediction moves between continents, keep the old
            # action if the pooled discounted evidence ranks it higher.
            alt=t[n]
            r=trust(s,dst,sl,'weighted')
            use=(s.D[i,k,alt]>2500)&(r[i,alt]>r[i,k])
            k=np.where(use,alt,k)
        if n:
            alt=t[2*v]
            gap=s.D[i,alt,k]
            use=(gap>200)&(gap<=2500)&(s.text[:,9:].sum(1)<3)
            k=np.where(use,alt,k)
        bank[v*2+n]=k
    return bank

def controls(name):
    b=cohort7(name)
    p,u,_=forecast(name);post=updated(b,p)
    i=b.i;reference=decide(visible(b))
    out={}
    for s,d in product([0,1],repeat=2):
        t=restore(b,table(name,s,d),s,d)
        tag=str(s)+str(d)
        for mode in ('novel','none','entropy'):
            q,now,n=utility9(b,post,u,s,d,mode,.5)
            out[mode+tag+'1']=score(b,simulate(b,t,q,n),reference)
            out[mode+tag+'0']=score(b,simulate(b,t,now,n),reference)
        out['fixed'+tag]=score(b,t[2*b.v+b.paid,i],reference)
    return out
if __name__=='__main__':
    data=[controls(ds) for ds in DEV]
    for key in ('novel','none','entropy','fixed'):
        print(key)
        for y in data:
            out={k[len(key):]:v for k,v in y.items() if k.startswith(key)}
            n=len(next(iter(out)))
            delta=[np.mean([out[k[:m]+'1'+k[m:]].sum()-out[k[:m]+'0'+k[m:]].sum() for k in ['00','01','10','11'] if n==3] if n==3 else [out[k[:m]+'1'+k[m:]].sum()-out[k[:m]+'0'+k[m:]].sum() for k in ['0','1']]) for m in range(n)]
            print(out['1'*n],np.array(delta))
