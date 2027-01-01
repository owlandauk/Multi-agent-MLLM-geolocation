from early26 import *
def release(ds):
    src=cohort7(ds)
    b,s,k,t,m=current24(ds);i=b.i
    p,u,_=forecast(ds);post=updated(src,p)
    q,now,n=route22(src,post,u)
    pilot=first_wave(src)
    v=take(q,i>=0,b.tie,b.vlim)
    pre=np.where(pilot,n[:,1],n[:,0])
    out={}
    for frac in [.25,.5,1.]:
        early=take(pre,i>=0,b.tie,int(b.nlim*frac))&v&~pilot
        signals=interim(src,early)
        signals[0,'constant']=i>=0
        for key,h in signals.items():
            for strength in [.1,.3]:
                z=assign26(src,q,n,early,-strength*h)
                out[frac,key,strength]=(b.hit[i,t[z,i]]-b.hit[i,k]).sum(0)
    return out
if __name__=='__main__':
    data=[release(ds) for ds in DEV]
    rows={key:np.stack([r[key] for r in data]) for key in data[0]}
    for k,v in sorted(rows.items(),key=lambda z:(z[1].sum(1).min(),z[1].sum()),reverse=True)[:8]:print(k,v[:2].sum(1),v[2])
    for k,v in sorted(rows.items(),key=lambda z:-z[1][-1].sum())[:4]:print(k,v[:2].sum(1),v[2])
