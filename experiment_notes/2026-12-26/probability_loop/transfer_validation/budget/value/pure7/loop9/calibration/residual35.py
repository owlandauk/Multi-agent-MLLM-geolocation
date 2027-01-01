from transition34 import *
def event35(b,t):
    i,D=b.i,b.D
    x,y=[np.where(j>=14,j-14,j) for j in (t[0],t[2])]
    before,after=D[i,x,6],D[i,y,6]
    analogous=D[i,b.a,6]
    gap=D[i,x,y]
    # Current terminal vs. the two pre-observation anchors.
    return dict(collapse=(after<200)&(before>2500),
                settle=(after<=750)&(analogous>2500),medoid=(D[i,y,b.a]<=750)&(analogous>2500),
                unsolved=(after>2500)&(D[i,y,b.a]>750),widen=(after>2500)&(before<=750),
                fresh=(after>2500)&(analogous<=2500),tight=(after<=200)&(analogous>750),
                gain=(after>analogous+750),loss=(after+750<analogous),
                switch=(after<=200)&(gap>200), drift=(after>200)&(gap>200))
def screen34():
    rows=[]
    for b,x,t,p,q,now,n,simple,h in compact32():
        delta=.2*np.minimum(x[:,7]-x[:,4],0.)
        q=q+delta;now=now+delta
        price,width=price29(b,p)
        def val(key,price):
            return h[b.i,simulate(b,t,key,price)].sum(0)
        ref=val(simple,n);old=val(q,n)
        data={}
        for key,event in event35(b,t).items():
            prob=expand30(b,p,event)
            for gain in [.06,-.06,.125,-.125]:
                z,y,r=branch34(b,p,now,n,event,prob,gain,price,width)
                value=val(z,r)
                data[key,gain]=np.r_[value-ref,(value-val(y,r)).sum(),value-old]
        rows.append(data)
    scores={k:np.stack([r[k] for r in rows]) for k in rows[0]}
    def stats(x):
        main=x[:3,:5].sum(1); small=x[3:,:5].sum(1)
        return (int(min(main.min(),x[:3,5].min())>0),int(x[:3,6:].sum(1).min()),int(x[2,6:].sum()),int((small>0).sum()-(small<0).sum()),int(small.sum()),int((x[3:,5]>0).sum()))
    for k,v in sorted(scores.items(),key=lambda z:stats(z[1]),reverse=True)[:9]:
        print(k,stats(v),v[:3,6:].sum(1),v[:3,5],v[2,6:],v[3:,6:].sum(0))
    return scores
if __name__=='__main__':screen34()
