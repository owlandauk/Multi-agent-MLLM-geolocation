from locked9 import *
def show(ds):
    b=cohort7(ds)
    t=table(ds);i=b.i
    c=decide(visible(b))
    hit=b.hit[i,t]
    ref=b.hit[i,c]
    fix=hit[2*b.v+b.paid,i]
    print(ds,'upper bound delta at each radius', (hit.max(0)-ref).sum(0))
    p,u,_=forecast(ds)
    q,now,n=utility9(b,updated(b,p),u,True,True,'novel',.5)
    v=take(q,i>=0,b.tie,b.vlim)
    buy=take(n[i,v.astype(int)],i>=0,b.tie,b.nlim)
    print('V alone, N alone', (hit[2*v+b.paid,i]-fix).sum(0),(hit[2*b.v+buy,i]-fix).sum(0))
    for typ,mask in [('added',v&~b.v),('lost',b.v&~v)]:
        print(typ,mask.sum(),(hit[2*v+buy,i]-fix)[mask].sum(0))
if __name__=='__main__':
    for ds in ('disjoint','original','yfcc4k'):show(ds)
