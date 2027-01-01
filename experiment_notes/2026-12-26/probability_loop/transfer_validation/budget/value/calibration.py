from screen import *
def assess(b):
    frozen(b)
    r=forecasts(*b.f)
    called=select(b,b.orders['plan'])
    data={}
    for tag in ['post','raw','pure','q3','same','broad']:
        net=r[tag+'net']
        ids=np.flatnonzero(b.pool)
        order=ids[np.lexsort((b.tie[ids],-net[ids]))]
        for k,m in [('all',ids),('X',called),('high',order[:b.limit]),('top',order[:len(ids)//10]),('low',order[-len(ids)//10:])]:
            h=b.delta[m]
            data[tag+k]=np.r_[len(h),r[tag+'fix'][m].sum()*5,r[tag+'loss'][m].sum()*5,(h>0).sum(),(h<0).sum(),h.sum()]
    return data
if __name__=='__main__':
    s=compare(assess,('123','145','245','345'))
    for k in ['postall','postX','posthigh','posttop','postlow','rawX','pureX','broadX','sameX','q3X']:
        print(k,s[k].mean(1).round(0).astype(int).tolist())
