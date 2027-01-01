"""Audit the binomial-opinion ablation, including dynamic cluster resampling."""
from stability import *
from dispatch import locate,xy,EMPTY,haversine,center,d
from policy import opinion

def info_for(b,mode='no_sl',city=True):
    e=evidence(b)
    v,x0,x1=two_scores(e,b['obs'],mode)
    if city:x0,x1=x0+2*e.city,x1+2*e.city
    return v,x0,x1

def resampled(b,info,v=.9,x=.9,rep=1000):
    # Repeated photographers can produce multiple copies of a row. Sort once, then
    # consume a quota of integer copies in priority order, splitting ties if needed.
    _,group=np.unique(b['group'],return_inverse=True)
    ng=int(group.max()+1)
    n=len(group)
    vs,x0,x1=info
    Vrank=np.lexsort((b['tie'], -vs))
    Xrank=np.lexsort((np.tile(b['tie'],2),-np.r_[x0,x1]))
    def top(m,priority,fraction):
        c=m[priority]
        quota=round(int(c.sum())*fraction)
        take=np.minimum(c,np.maximum(0,quota-c.cumsum()+c))
        k=np.empty_like(take)
        k[priority]=take
        return k
    rng=np.random.default_rng(20261228)
    effects=[]
    delta=b['hit']-b['ref'][:,None,:]
    for i in range(rep+1):
        m=np.ones(n,dtype=int) if not i else np.bincount(rng.integers(ng,size=ng),minlength=ng)[group]
        choose=top(m,Vrank,v)
        w0=m-choose
        use=top(np.r_[w0*b['eligible'][:,0],choose*b['eligible'][:,1]],Xrank,x)
        off,on=use[:n],use[n:]
        if not i:
            rt=schedule(b,info,v,x)
            assert np.array_equal(choose,rt[0]) and np.array_equal(off+on,rt[1])
            continue
        net=sum(w@delta[:,j,:] for j,w in enumerate((w0-off,off,choose-on,on)))
        effects.append(np.r_[net*100/m.sum(),(m@b['refx']-use.sum())*100/m.sum()])
    effects=np.array(effects)
    gains=effects[:,:5]
    rate=effects[:,5]
    return dict(reps=rep,all5=float((gains.min(1)>0).mean()),all5_and_lower_cost=float(((gains.min(1)>0)&(rate>0)).mean()),
                mean95=np.percentile(gains.mean(1),[2.5,97.5]).tolist(),
                point95=np.percentile(gains,[2.5,97.5],axis=0).tolist(),
                frequency=(gains>0).mean(0).tolist())

def verify_scalar(b,ds,reader,r):
    # Re-derive eligibility and V observations from the scalar dispatcher,
    # then query X on selected rows only. Validate final coordinates and hits.
    mv,mx,eligible=r[:3]
    rows=reader.data[ds]['rows']
    assert [row['id'] for row in rows]==b['ids'].tolist()
    s=reader.split(ds)
    expected=s.P[s.i,b['idx'][s.i,2*mv+mx]]
    expected_hits=hits(b,*r)
    for i,a in enumerate(rows):
        calls=[]
        def ask(key):
            assert key not in calls
            calls.append(key)
            if key=='X' and not mx[i]:return EMPTY
            return a[key]
        direct=[a['B'],*a['C']]
        coord=locate(direct,a['G'],mv[i],ask)
        assert ('V' in calls)==mv[i] and ('N' in calls)==b['refn'][i]
        assert ('X' in calls)==eligible[i] and (not mx[i] or 'X' in calls)
        if mv[i]:
            outcome=0 if 'X' not in calls else 2 if xy(a['V']) and d(center(direct),a['V'])>750 else 1
            assert outcome==b['obs'][i]
        assert (coord is None and np.isnan(expected[i]).all()) or np.array_equal(coord,expected[i])
        dist=haversine(*coord,*a['gt']) if coord else np.inf
        assert np.array_equal(dist<=T,expected_hits[i])

def check_decision(b,ds,r):
    # Reproduce routing using only observed fields. Preserve X eligibility when V was skipped.
    mv,mx,elig=r[:3]
    altered=b.copy()
    altered['obs']=b['obs'].copy()
    altered['obs'][~mv]=77
    altered['eligible']=b['eligible'].copy()
    altered['eligible'][np.arange(len(mv)),(~mv).astype(int)]^=True
    for key in ('ref','hit','idx','group','ids','step','missing'):altered.pop(key)
    other=pick(altered,mode='no_sl')
    assert all(np.array_equal(a,z) for a,z in zip(other,r))

def run_robust(ds,reader):
    b=load(ds)
    e=evidence(b)
    old=route(b,plan(e,'spread'),.90,1.,'spread')
    base=pick(b,1.,1.)
    info=info_for(b)
    r=pick(b,mode='no_sl')
    check_decision(b,ds,r)
    verify_scalar(b,ds,reader,r)
    print(ds,'scalar validated',flush=True)
    best=describe(b,r,old,base)
    best['batch']=order_check(b,info,.9,.9)
    best['cluster_reallocate']=resampled(b,info)
    best['monotone_repair']=int(radial(e,'no_sl')[3].sum())
    best['comparators']={}
    hh=hits(b,*r)
    def compare(name,alt):
        change=hh-hits(b,*alt)
        best['comparators'][name]=dict(effect=bootstrap(change,b['group']),
           changed_V=int((r[0]!=alt[0]).sum()),changed_X=int((r[1]!=alt[1]).sum()),
           extra_X=int(r[1].sum()-alt[1].sum()))
    compare('shrink',pick(b))
    compare('no_city',pick(b,mode='no_sl',city=False))
    compare('no_rescue',pick(b,mode='no_sl',weight=0.))
    # Preserve the same binomial prior, change the planning components separately.
    q,p,post,fx=solve(e,'no_sl')
    vscore,x0,x1=info
    def control(info):
        alt=schedule(b,info,v=.9,x=.9)
        assert alt[0].sum()==r[0].sum() and alt[1].sum()==round(.9*alt[2].sum())
        return alt
    compare('open_loop',control((vscore,x0,x0)))
    assert best['comparators']['open_loop']['extra_X']==0
    prob,post_v=condition(p,L_V)
    myopic=loss(p)-(prob*loss(post_v)).sum(1)+.2*p[:,0]*L_V[0,0]
    compare('myopic',control((myopic,x0,x1)))
    compare('confidence',control((p[:,0],1-p[:,0]+2*e.city,1-post[np.arange(len(p)),b['obs'],0]+2*e.city)))
    table=[]
    for v in (.8,.85,.9,.95,1.):
        for x in (.80,.85,.90,.95,.98,1.):
            alt=schedule(b,info,v,x)
            table.append(row(ds,b,f'binomial_{v}_{x}',alt))
    for alpha in (.8,.9,1.05):
        table.append(row(ds,b,'likelihood_'+str(alpha),pick(b,mode='no_sl',alpha=alpha)))
    for price in (0.,.01,.03):
        table.append(row(ds,b,'price_'+str(price),pick(b,mode='no_sl',price=price)))
    for label,alt in [('no_city',pick(b,mode='no_sl',city=False)),('no_rescue',pick(b,mode='no_sl',weight=0.)),
                      ('open_loop',control((vscore,x0,x0))),('myopic',control((myopic,x0,x1)))]:
        table.append(row(ds,b,label,alt))
    # Same quota and observed labels, only the prior changes.
    with gzip.open(HERE/(ds+'_binomial.csv.gz'),'wt') as f:
        writer=csv.writer(f)
        writer.writerow(['id','group','V','X','N','V3_X','eligible_X','V3','binomial','previous'])
        oldhits=hits(b,*old)
        for i in range(len(hh)):
            writer.writerow([b['ids'][i],b['group'][i],int(r[0][i]),int(r[1][i]),int(b['refn'][i]),int(b['refx'][i]),int(r[2][i]),
                             *[''.join(map(str,v)) for v in (b['ref'][i],hh[i],oldhits[i])]])
    print(ds,best['subsets']['all']['net'],best['cluster_reallocate']['all5'],best['batch']['all5'],flush=True)
    return table,best

if __name__=='__main__':
    reader=Reader()
    table=[]
    audit={}
    for ds in [DEV]+TEST:
        rows,audit[ds]=run_robust(ds,reader)
        table.extend(rows)
    write('binomial.csv',table)
    dump('robust.json',audit)

