"""Partial N purchase prior to committing the non-pilot V allocation."""
from contingent25 import *
def interim(b,early,sl=True,dst=True):
    s=visible(b,np.zeros(len(early),bool),early)
    w=s.spec[:,9:]*s.text[:,9:]
    i,D,a=b.i,s.D,s.a
    ok=s.ok[:,9:]
    geo=D[:,6,9:];raw=D[i,a,9:]
    agreement=D[:,9:,9:]
    outputs={}
    for r in (200,750,2500):
        support=(agreement<=r)&ok[:,None]
        main=(support.sum(2).max(1)-1).clip(0,4)/4
        g=(geo<=r).mean(1)
        direct=(raw<=r).mean(1)
        other=((geo>r)&(raw>r)&w).mean(1)
        # Opinions on the proposition that the main direct region is correct.
        d=opinion((D[i,a,:6]<=r).sum(1),s.ok[:,:6].sum(1),sl)
        e=opinion((raw<=r).sum(1),ok.sum(1),sl)
        conf=combine(d,e,dst)
        unmet=1.-abs(2*conf-1)
        outputs.update({(r,'direct'):direct,(r,'g'):g,(r,'new'):other,(r,'unknown'):unmet,
                        (r,'wide'):1-main,(r,'margin'):1-abs(direct-g),
                        (r,'ambiguous'):(1-main)*(1-np.maximum(g,direct)),(r,'focus'):main*(1.-np.maximum(g,direct))})
    outputs[0,'empty']=1.-w.mean(1)
    return outputs
def early26(b,q,n):
    v=take(q,b.i>=0,b.tie,b.vlim)
    buy=take(n[:,0],b.i>=0,b.tie,b.nlim)
    return buy&~v
def assign26(b,q,n,early,bonus):
    val=q+early*bonus
    v=take(val,b.i>=0,b.tie,b.vlim)
    paid=take(n[b.i,v.astype(int)]+5*early,b.i>=0,b.tie,b.nlim)
    assert np.all(paid[early]) and np.all(v[first_wave(b)])
    return 2*v+paid
def scan(ds):
    src=cohort7(ds)
    b,s,k,t,m=current24(ds);i=b.i
    p,u,_=forecast(ds);post=updated(src,p)
    q,now,n=route22(src,post,u)
    early=early26(src,q,n)
    assert np.array_equal(assign26(src,q,n,early,0.),m)
    # Only profile optional observations already acquired by the early batch.
    print(ds,'early',early.sum(),'V if all', (b.hit[i,t[3]]-b.hit[i,k])[early].sum(0))
    signals=interim(src,early)
    out={}
    for key,h in signals.items():
        for amp in [.05,.15,.4]:
            z=assign26(src,q,n,early,amp*h)
            out[key,amp]=(b.hit[i,t[z,i]]-b.hit[i,k]).sum(0)
    return out
if __name__=='__main__':
    data=[scan(ds) for ds in DEV]
    rows={key:np.stack([r[key] for r in data]) for key in data[0]}
    for k,v in sorted(rows.items(),key=lambda z:(z[1].sum(1).min(),z[1].sum()),reverse=True)[:9]:print(k,v[:2].sum(1),v[2])
