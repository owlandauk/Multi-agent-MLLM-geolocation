"""Second, development-only pass. Combine the two fixed scale winners with routing."""
from replay import *
from scipy.stats import binomtest


def variant(s,q,branch=None,no_m=False):
    a=s.med(C+Q) if q else s.A
    return scale(s,a,v=branch!=V,x=branch!=X,fine=500 if q else 999,rule='off' if no_m else 'city')


def mechanism(s,q):
    # Compare keep, city-only, source-backed regional override, extreme-only and guard.
    a=s.med(C+Q) if q else s.A
    primary=variant(s,q)
    before=variant(s,q,no_m=True)
    m=s.M
    used=(s.support>=3)&(s.d(a,m)>2000)&(s.d(G,m)<=750)&s.valid(a)
    weak=used&~s.mcity
    # Candidate precision is provenance-based. One aggregate country vote per family.
    support=(s.d(m,X)<1500).astype(int)+(s.d(m,V)<1500)+(s.d(m,B)<1500)
    if q: support+=(s.d(m,s.med(Q))<1500)
    votes=s.supports(a,C,750)
    out={'Primary':primary,'NoM':before,'AllM':np.where(used,m,before)}
    for t in (2500,5000,7500,10000):
        far=s.d(a,m)>t
        for tag,test in [('far',far),('backed',far&(support>=1)),('weak',far&(votes<=2)),
                         ('veto',far&(votes<=2)&(s.support>=4))]:
            out[tag+str(t)]=np.where(weak&test,m,primary)
    # A name cluster is allowed to support a country-matching direct point instead.
    src=s.cc[s.i,m]
    for limit in (750,1500,3000):
        best=primary.copy()
        for j in (s.med(Q) if q else B,B,G,X,V):
            fine=s.street[:,j]|s.city[:,j] if isinstance(j,int) and j in [V,G] else True
            same=(src!='')&(src==s.cc[s.i,j])
            best=np.where(weak&same&fine&(s.d(j,m)<=limit),j,best)
        out['regional'+str(limit)]=best
    # Duplicate geographic clusters should not generate multiple independent votes.
    close=(s.supports(a,C,750)>=3)
    mc=s.med_var(N,s.city[:,N]&s.ok[:,N])
    for n in (2,3):
        cluster=((s.distcols(mc,N)<=750)&s.city[:,N]).sum(1)>=n
        trigger=cluster&(s.d(a,mc)>2000)&(s.d(G,mc)<=750)&s.valid(a)
        out['citycluster'+str(n)]=np.where(trigger,mc,before)
        out['guardedcluster'+str(n)]=np.where(trigger&~close,mc,before)
    return out


def random_test(gain,mask):
    rng=np.random.default_rng(SEED)
    values=gain.sum(1)
    draws=rng.multivariate_hypergeometric(np.bincount(values+5,minlength=11),int(mask.sum()),size=10000)
    sims=draws@np.arange(-5,6)
    return float((1+np.sum(sims>=values[mask].sum()))/10001)


def run(dev,s,q,oof):
    out=mechanism(s,q)
    stats={}
    full=out['Primary']
    a=s.med(C+Q) if q else s.A
    coarse=s.spread(a,C+Q if q else C)
    for skip,tag in [(X,'X'),(V,'V')]:
        # A skipped branch cannot enter through a derived feature or alternative.
        y=dev.hit(variant(dev,q)).astype(int)-dev.hit(variant(dev,q,skip))
        mu=fit_predict(dev,s,q,skip,y,oof)
        low=variant(s,q,skip)
        realized=s.hit(full).astype(int)-s.hit(low)
        out[tag+'_off']=low
        for label,signal in [('net',mu.mean(1)),('fine',mu[:,:2].mean(1)),('coarse',mu[:,2:].mean(1)),
                             ('safe',mu.mean(1)+.5*mu.min(1)),('spread',coarse),('random',np.zeros(s.n))]:
            # No signal below uses the withheld prediction.
            for b in (25,50,75,90):
                mask=mask_top(signal,b/100,s.tie)
                k=f'{tag}_{label}{b}'
                out[k]=np.where(mask,full,low)
                stats[k]=dict(calls=int(mask.sum()),rate=float(mask.mean()),
                              random_pp=float(((mask-mask.mean())[:,None]*realized).mean()*100),
                              random_p=random_test(realized,mask) if label=='net' else None)
        for rate in (0.,.001,.005,.01,.02):
            mask=mu.mean(1)>rate
            k=tag+'_stop_'+str(rate)
            out[k]=np.where(mask,full,low)
            stats[k]=dict(calls=int(mask.sum()),rate=float(mask.mean()),
                          random_pp=float(((mask-mask.mean())[:,None]*realized).mean()*100),
                          random_p=random_test(realized,mask))
    # Cross-fitted sequential policy: same fixed pre-call predictions, budget decoupled
    # from acceptance. Probe conditional score for extra Q3 draws using only 7B/32B outputs.
    if q:
        low=variant(s,False)
        gain=dev.hit(variant(dev,True)).astype(int)-dev.hit(variant(dev,False))
        mu=fit_predict(dev,s,False,None,gain,oof)
        realized=s.hit(full).astype(int)-s.hit(low)
        for label,signal in [('net',mu.mean(1)),('random',np.zeros(s.n)),('spread',s.spread(s.A,C))]:
            for b in (25,50,75,90):
                mask=mask_top(signal,b/100,s.tie)
                k=f'Q_{label}{b}'
                out[k]=np.where(mask,full,low)
                stats[k]=dict(calls=int(mask.sum()),rate=float(mask.mean()),
                              random_pp=float(((mask-mask.mean())[:,None]*realized).mean()*100),
                              random_p=random_test(realized,mask) if label=='net' else None)
        for b in (3,4):
            anchor=s.med(C+Q[:b])
            out[f'Q_N{b}']=scale(s,anchor,rule='city',fine=500)
        u=s.spread(s.med(Q[:3]),Q[:3])
        mask=mask_top(u,.5,s.tie)
        out['Q_Nadaptive']=np.where(mask,full,out['Q_N3'])
        out['Q_Nrandom']=np.where(mask_top(np.zeros(s.n),.5,s.tie),full,out['Q_N3'])
    # Direct, counterfactual checks on distinct branch decisions.
    results={}
    for k,j in out.items():
        d=summary(s,j)
        if k in stats:d.update(stats[k])
        d['vs_primary']=summary(s,j,s.hit(full))['net']
        results[k]=d
    return out,results


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['dev','apply'])
    parser.add_argument('archive',type=Path)
    args=parser.parse_args()
    data=json.load(gzip.open(args.archive))
    lock=Path('freeze2.json')
    cfg=dict(code=sha(__file__),source=codehash(),prior=sha('freeze.json'))
    plan=json.load(open('freeze.json'))
    assert plan['code']==codehash()
    assert plan['selected']['scale']=='S_city_999' and plan['selected']['plus_rule']=='Q_Mix_city_fine'
    assert plan['inputs']=={k:v['hashes'] for k,v in data.items()}
    dev=Split(data['im2gps3k'],'im2gps3k')
    oof=args.stage=='dev'
    if oof:cfg['choices']={}
    else:
        saved=json.load(open(lock)); choices=saved.pop('choices')
        assert cfg==saved
    for ds in (['im2gps3k'] if oof else ['yfcc4k','yfcc26k']):
        s=dev if oof else Split(data[ds],ds)
        for q in ([False,True] if s.hasQ else [False]):
            name='expanded' if q else 'same'
            out,res=run(dev,s,q,oof)
            if oof:
                # Select one consensus and one capped EGR policy per branch from dev only.
                choices=cfg['choices']
                choices[name]={}
                targets={'scale':[k for k in res if '_' not in k]}
                for branch in (['X','V','Q'] if q else ['X','V']):
                    targets[branch]=[k for k in res if k.startswith(branch+'_net') or k.startswith(branch+'_stop_')]
                for key,options in targets.items():
                    choices[name][key]=max(options,key=lambda k:(score(res[k]['net']),-res[k].get('calls',0)))
            for key in set(choices[name].values())|{'Primary','X_net50','V_net50','X_net75','V_net75','Q_net50','Q_Nadaptive'}:
                if key not in out:continue
                delta=s.hit(out[key]).astype(int)-s.h0
                res[key].update(uncertainty(delta,s.group if oof else None))
            print(ds,name,[(k,res[k]['net']) for k in ['Primary']+list(choices[name].values())],flush=True)
            Path(f'{ds}_{name}.json').write_text(json.dumps(dict(n=s.n,selected=choices[name],results=res),allow_nan=False))
        if not oof:del s
    if oof:
        if lock.exists():assert cfg==json.loads(lock.read_text())
        else:lock.write_text(json.dumps(cfg,indent=2))

if __name__=='__main__':main()
