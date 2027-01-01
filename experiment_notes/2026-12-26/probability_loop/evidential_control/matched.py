"""One-factor-at-a-time comparisons under exactly equal branch counts."""
from robust import *

def prior_ablation(e,variant):
    levels=[]
    for rad in (200.,750.,2500.):
        f=1/(1+(e.distance/rad)**2)
        g=1/(1+(e.geo/rad)**2)
        valid=e.distance<1e5
        use=e.city&(e.geo<1e5)
        if variant=='raw':
            # No subjective opinions or DST. Pool one vote per valid sample including G.
            y=(f*valid).sum(1)+g*use
            n=valid.sum(1)+use
            levels.append(np.where(n>0,y/np.maximum(n,1),.5))
            continue
        a,b,u=opinion(2*f-1,valid,variant=='shrink').T
        c,d,v=opinion(2*g[:,None]-1,use[:,None],False).T
        if variant=='no_prior':
            # Convert direct frequencies directly into committed masses. Empty is unknown.
            n=valid.sum(1)
            a=(f*valid).sum(1)/np.maximum(n,1)
            u=(n==0).astype(float)
            b=1-a-u
            c=g*use
            v=(~use).astype(float)
            d=1-c-v
        k=a*d+b*c
        yes=a*c+a*v+u*c
        if variant=='mean':val=.5*(a+u/2+c+v/2)
        elif variant=='dempster':val=(yes+.5*u*v)/(1-k)
        elif variant=='direct':val=a+u/2
        else:val=yes+.5*(k+u*v)
        levels.append(val)
    cdf=np.maximum.accumulate(np.stack(levels,axis=1),axis=1)
    p=np.diff(np.column_stack((np.zeros(len(cdf)),cdf,np.ones(len(cdf)))),axis=1)
    assert np.min(p)>-1e-10
    return p

def ablate(b,key,count):
    e=evidence(b)
    p=prior_ablation(e,key)
    prob,post=condition(p,L_V)
    def x_gain(bel):
        a,bx=condition(bel,L_X)
        return loss(bel)-(a*loss(bx)).sum(-1)+(.0 if key=='no_rescue' else .2)*(bel[...,2]*L_X[2,1]+bel[...,3]*L_X[3,2])
    gain=loss(p)-(prob*loss(post)).sum(1)+.2*p[:,0]*L_V[0,0]
    future=np.maximum(0,x_gain(post)-.003)
    future[:,0]=0
    q=gain+(prob*future).sum(1)-np.maximum(0,x_gain(p)-.003)
    if key=='myopic':q=gain
    elif key=='confidence':q=p[:,0]
    elif key=='spread':q=-np.minimum(e.distance,20040).mean(1)
    mv=allocate(q,e.tie,np.ones(len(p),bool),.9)
    eligible=np.where(mv,b['eligible'][:,1],b['eligible'][:,0])
    after=p.copy()
    if key!='open_loop':after[mv]=post[mv,b['obs'][mv]]
    x=x_gain(after)
    if key=='confidence':x=1-after[:,0]
    if key=='spread':x=-q
    if key!='no_city':x=x+(np.ptp(x)+1)*e.city
    assert count<=eligible.sum()
    mx=allocate(x,e.tie,eligible,count/eligible.sum())
    assert mx.sum()==count
    return mv,mx,eligible

def matched(ds):
    b=load(ds)
    ref=pick(b,mode='no_sl')
    h=hits(b,*ref)
    table=[]
    for key in ['binomial','raw','no_prior','mean','direct','dempster','shrink','no_city','no_rescue',
                'open_loop','myopic','confidence','spread']:
        alt=ablate(b,key,int(ref[1].sum()))
        if key=='binomial':
            assert all(np.array_equal(r,s) for r,s in zip(ref,alt))
        r=row(ds,b,key,alt)
        diff=h-hits(b,*alt)
        lo,hi=paired(diff,b['group'])['macro95']
        r.update(effect_pp=pp(diff),lo=lo,hi=hi,V_swaps=int((ref[0]!=alt[0]).sum()//2),
                 X_swaps=int((ref[1]!=alt[1]).sum()//2))
        table.append(r)
    print(ds,[(r['policy'],round(r['effect_pp'],3)) for r in table])
    return table

if __name__=='__main__':
    rows=[]
    for ds in [DEV]+TEST:rows.extend(matched(ds))
    write('matched.csv',rows)

