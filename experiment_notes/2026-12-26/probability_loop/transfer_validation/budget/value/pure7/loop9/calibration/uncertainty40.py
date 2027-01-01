"""Plan before V using uncertainty about the original six numeric geolocations."""
from routing39 import *
from option29 import price29
from scenarios14 import groups
def prepare40():
    seq=groups()
    for j,(b,t,p,q,now,n,simple,h,*_) in enumerate(scenarios39()):
        off=np.zeros_like(b.i,bool)
        lex=access37(DEV[min(j,2)],b,visible(b,off,off))
        # Fixed C11 terminal to isolate any routing improvement.
        c=np.stack([decide(visible(b,np.full(len(b.i),bool(a//2)),np.full(len(b.i),bool(a%2)))) for a in range(4)])
        yield b,t,p,q,now,n,simple,h,lex,c
def metrics40(b,lex):
    i,a=b.i,b.a
    xy=b.P[:,:7]
    word=lex.places[:,:7]
    shift=geo(word,xy)
    known=np.isfinite(shift)
    coarse=np.nan_to_num(shift,nan=200)
    confidence=1/(1+(coarse/200)**2)
    d=b.D[i,a,:6]
    level=(d<=750)
    cnt=level.sum(1).clip(1)
    consistent=(level*confidence[:,:6]).sum(1)/cnt
    outside=(lex.pos[:,:7]==0)
    return dict(med=confidence[i,a],support=consistent,plain=confidence[:,:6].mean(1),G=confidence[:,6],
                mixed=confidence[:,6]-consistent, conflict=known[i,a]&(shift[i,a]>200),
                country=outside[i,a],false=outside[:,:6].mean(1),any=outside[:,:6].any(1),
                verify=(known[:,:6]&(shift[:,:6]<=25)).mean(1),
                vague=(~known[:,:6]).mean(1),away=(shift[:,:6]>200).mean(1),
                collapse=geo(xy[i,a],word[:,6])<=200)
def controls40(b,p,q,now,n,simple,lex):
    yield 'current',q,now,n
    cost,width=price29(b,p)
    for name,val in metrics40(b,lex).items():
        w=val-val.mean()
        for gain in [-.05,.05]:
            z=gain*w
            yield (name,gain,'now'),q+z,now+z,n
            yield (name,gain,'cont'),q+(q-now)*z*10,now,n
def screen40(fn):
    rows=[]
    for b,t,p,q,now,n,simple,h,lex,c in prepare40():
        def val(key,price):
            m=routes(b,key,price)
            return h[b.i,t[m,b.i]].sum(0),h[b.i,c[m,b.i]].sum()
        ref,_=val(simple,n);old,base=val(q,n)
        flat=h[b.i,c[2*b.v+b.paid,b.i]].sum()
        data={}
        for key,z,y,r in fn(b,p,q,now,n,simple,lex):
            value,c11=val(z,r)
            myopic,flatmy=val(y,r)
            data[key]=np.r_[value-ref,(value-myopic).sum(),value-old,c11-flat,c11-flatmy]
        rows.append(data)
    scores={k:np.stack([r[k] for r in rows]) for k in rows[0]}
    def stats(x):
        main=x[:3,:5].sum(1); small=x[3:,:5].sum(1)
        return (int(min(main.min(),x[:3,5].min(),x[:3,11].min())>0),int(min(x[:3,6:11].sum(1).min(),0)),int((small>0).sum()-(small<0).sum()),int(small.sum()),int((x[3:,5]>0).sum()))
    for k,v in sorted(scores.items(),key=lambda z:stats(z[1]),reverse=True)[:8]:
        print(k,stats(v),v[:3,6:11].sum(1),v[:3,5],v[:3,11],v[2,6:11],v[3:,6:11].sum(0))
    return scores
if __name__=='__main__':screen40(controls40)
