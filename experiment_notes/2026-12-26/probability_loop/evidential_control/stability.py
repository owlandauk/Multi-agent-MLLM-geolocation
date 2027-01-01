"""Audit savings and paired differences, including failed variants and order sensitivity."""
from nested import *
from decision import request_v,request_x
from rescue import scores

def pick(b,v=.9,x=.9,model='nested',city=True,mode='full',alpha=1.,weight=.2,price=.003):
    e=evidence(b)
    mv,state=request_v(e,v,model,mode,alpha,weight,price)
    eligible=np.where(mv,b['eligible'][:,1],b['eligible'][:,0])
    mx,after,priority=request_x(e,mv,state,b['obs'][mv],eligible,x,city)
    return mv,mx,eligible,after,priority

def precompute(b,model,city):
    e=evidence(b)
    if model=='nested':q,a,c=two_scores(e,b['obs'])
    else:
        q,p,post,fx=scores(e)
        a,c=fx(p),fx(post[np.arange(len(p)),b['obs']])
    if city:
        a=a+2*e.city
        c=c+2*e.city
    return q,a,c

def order_check(b,info,v,x,size=100):
    rng=np.random.default_rng(20261228)
    n=len(b['ids'])
    out=[]
    # Sort inside random mini-batches. Retain the rounded final partial batch.
    for _ in range(100):
        batch=rng.permutation(n)//size
        def select(score,eligible,quota):
            ids=np.flatnonzero(eligible)
            order=ids[np.lexsort((b['tie'][ids],-score[ids],batch[ids]))]
            count=np.bincount(batch[order],minlength=int(batch.max())+1)
            offset=np.arange(len(ids))-(count.cumsum()-count)[batch[order]]
            result=np.zeros(n,bool)
            result[order]=offset<np.rint(quota*count)[batch[order]]
            return result
        mv=select(info[0],np.ones(n,bool),v)
        mx=select(np.where(mv,info[2],info[1]),np.where(mv,b['eligible'][:,1],b['eligible'][:,0]),x)
        d=hits(b,mv,mx)-b['ref']
        net=d.sum(0)
        out.append([int(net.min()>0),pp(d),int(mx.sum()),int(mv.sum()),*net.tolist()])
    return dict(orderings=len(out),all5=int(np.sum(np.array(out)[:,0])),columns=['pp','X','V',*map(str,T)],
                percentiles_5_50_95=np.percentile(np.array(out)[:,1:],[5,50,95],axis=0).tolist())

def describe(b,r,prev,base):
    mv,mx,eligible=r[:3]
    hh=hits(b,*r)
    delta=hh-b['ref']
    stats={k[5:]:bootstrap(delta[mask],b['group'][mask]) for k,mask in b.items() if k.startswith('mask_')}
    low=hits(b,mv,np.zeros(len(mv),bool))
    high=hits(b,mv,eligible)
    expected=low+(high-low)*(mx.sum()/eligible.sum())
    # Compare against a random allocation preserving the exact X counts by city status.
    strat=low.astype(float)
    for mask in (b['city'],~b['city']):
        count=eligible[mask].sum()
        if count:strat[mask]+=(high-low)[mask]*(mx[mask].sum()/count)
    return dict(subsets=stats,vs_previous90=paired(hh-hits(b,*prev),b['group']),
        vs_unrestricted=paired(hh-hits(b,*base),b['group']),vs_random_X=pp(hh-expected),
        vs_stratified_random_X=pp(hh-strat),vs_eligible_X=pp(hh-high),
        known_steps_total=int(b['step'].sum()),known_steps_saved=int(b['step'][~mv].sum()),
        missing_steps_any=int(b['missing'].sum()),total_X=int(b['refx'].sum()),V=int(mv.sum()),X=int(mx.sum()),
        saved_X=int(b['refx'].sum()-mx.sum()),saved_V=int((~mv).sum()),N=int(b['refn'].sum()))

def run_stability(ds):
    b=load(ds)
    old=route(b,plan(evidence(b),'spread'),.90,1.,'spread')
    base=pick(b,1.,1.)
    table=[]
    audit={}
    for model in ['nested','binary']:
        info=precompute(b,model,True)
        for v in (.8,.85,.9,.95,1.):
            for x in (.8,.85,.9,.95,.98,1.):
                name=f'{model}_{v}_{x}'
                rt=schedule(b,info,v,x)
                table.append(row(ds,b,name,rt))
                if (v,x) not in ((.9,.9),(.9,.95),(.95,.95),(.85,.9),(.9,.98)):continue
                current=pick(b,v,x,model)
                assert np.array_equal(rt[0],current[0]) and np.array_equal(rt[1],current[1])
                a=audit[name]=describe(b,rt,old,base)
                if (v,x)==(.9,.9):
                    a['batch']=order_check(b,info,v,x)
                    print(ds,name,a['subsets']['all']['net'],a['batch']['all5'],a['vs_random_X'],flush=True)
                    ablation={}
                    for key in ['no_sl','no_dst','myopic','open_loop','support','dempster','no_city','no_rescue']:
                        s=pick(b,v,x,model,city=key!='no_city',
                          mode=key if key not in ('no_city','no_rescue') else 'full',weight=0 if key=='no_rescue' else .2)
                        contrast=hits(b,*rt)-hits(b,*s)
                        ablation[key]=dict(mean=pp(contrast),net=contrast.sum(0).tolist(),
                          nV=int(np.sum(rt[0]!=s[0])),nX=int(np.sum(rt[1]!=s[1])),
                          extra_X=int(rt[1].sum()-s[1].sum()),paired=paired(contrast,b['group']))
                        table.append(row(ds,b,name+'_'+key,s))
                    a['ablation']=ablation
                    for alpha in (.80,.90,1.05):
                        s=pick(b,v,x,model,alpha=alpha)
                        table.append(row(ds,b,name+'_likelihood_'+str(alpha),s))
                    for price in (0.,.01,.03):
                        s=pick(b,v,x,model,price=price)
                        table.append(row(ds,b,name+'_price_'+str(price),s))
    for name,v,x in [('rescue',.9,.95),('main',.95,.95),('second',.9,.95)]:
        r=pick(b,v,x,'binary',city=False,weight=.2 if name=='rescue' else 0.)
        audit[name]=describe(b,r,old,base)
        if name=='rescue':
            audit[name]['batch']=order_check(b,precompute(b,'binary',False),v,x)
    vbase=pick(b)
    verdict=hits(b,*vbase)
    with gzip.open(HERE/(ds+'_final.csv.gz'),'wt') as f:
        writer=csv.writer(f)
        writer.writerow(['id','group','V','X','N','V3_X','X_eligible','V3','nested','old'])
        oldhits=hits(b,*old)
        for i in range(len(verdict)):
            writer.writerow([b['ids'][i],b['group'][i],int(vbase[0][i]),int(vbase[1][i]),int(b['refn'][i]),int(b['refx'][i]),int(vbase[2][i]),
                             *[''.join(map(str,v)) for v in (b['ref'][i],verdict[i],oldhits[i])]])
    return table,audit

if __name__=='__main__':
    assert __debug__ and json.loads((HERE/'comparison_lock.json').read_text())==spec()
    table=[]
    audit={}
    for ds in [DEV]+TEST:
        rows,audit[ds]=run_stability(ds)
        table.extend(rows)
    write('stability.csv',table)
    dump('stability.json',audit)

