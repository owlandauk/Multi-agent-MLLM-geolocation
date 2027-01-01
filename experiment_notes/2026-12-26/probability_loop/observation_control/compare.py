"""Equal-count comparison, uncertainty and targeted ablations."""
from experiment import *
from model import kernel,cond
import collections
frozen=json.loads((HERE4/'dev_lock.json').read_text())
assert frozen['hashes']==manifest()
SELECT=frozen['policy']
OBS=frozen['observation']
OLD_CONFIG=config(channel='old')

def controls():
    return dict(previous=OLD_CONFIG,geometry=config(),observation=OBS,selected=SELECT,
        no_SL=dict(SELECT,ablation='no_sl'),mean_prior=dict(SELECT,ablation='mean'),
        no_DST=dict(SELECT,ablation='mean',vk='mean_u'),
        no_conflict_transfer=dict(SELECT,vk='uncommitted'),
        raw=dict(SELECT,ablation='raw',vk='none'),dempster=dict(SELECT,ablation='dempster',vk='dempster_u'),
        no_update=dict(SELECT,feedback='off'),myopic=dict(SELECT,ablation='myopic'),
        no_echo=dict(SELECT,channel='geometry',mix=0.),no_city=dict(SELECT,protect=False),
        no_loo=dict(SELECT,model='uniform'),neutral=dict(SELECT,model='loo'),
        direct_conflict=dict(SELECT,vk='seek'),avoid_conflict=dict(SELECT,vk='avoid'),
        residual_conflict=dict(SELECT,xk='residual',wx=.2),V_conflict=dict(SELECT,xk='opposition',wx=.2),
        no_planning=dict(SELECT,feedback='off',ablation='myopic'),
        resolution_discount=dict(SELECT,feedback='discount'),dependence=dict(SELECT,feedback='dependent'))

def setup(b,c,tab=None):
    e,s,q=start(b,c,tab)
    if c['vk']=='mean_u':
        valid=e.d<1e5
        valid[np.arange(len(valid)),e.medoid]=False
        u=.5*(2/(valid.sum(1)+2)+2/(2+(e.city&(e.g<1e5)).astype(float)))
        q=q+c['wv']*u
    if c['vk']=='uncommitted':q=q+c['wv']*(s['u']-s['k']).mean(1)
    if c['vk']=='dempster_u':q=q+c['wv']*((s['u']-s['k'])/(1-s['k'])).mean(1)
    return e,s,q

def route4(ds,b,c,tab=None):
    return run(b,QUOTAS[ds],c,cache=setup(b,c,tab))

def alternatives(ds,b,plans):
    out={}
    for name,c in plans.items():
        out[name]=route4(ds,b,c)
    original=pick(b,mode='no_sl')
    assert all(np.array_equal(a,z) for a,z in zip(out['previous'][:3],original[:3]))
    return out

def diagnose(ds,b,policies):
    prior={}
    for name,c in controls().items():
        if name in ('observation','geometry','previous','no_echo','no_loo','neutral','no_SL','no_DST','raw','resolution_discount','dependence'):
            prior[name]=proper(b,c)
    ref=policies['selected']
    mv,mx,el,post,priority=ref
    pred=hits(b,*ref)
    before=hits(b,*policies['previous'])
    table=[]
    for name,r in policies.items():
        other=hits(b,*r)
        change=pred-other
        lo,hi=paired(change,b['group'])['macro95']
        item=row(ds,b,name,r)
        item.update(vs_previous=pp(other-before),selected_minus_control=pp(change),lo=lo,hi=hi,
           swaps_V=int((r[0]!=mv).sum()//2),swaps_X=int((r[1]!=mx).sum()//2))
        item.update({f'effect_{t}':int(net) for t,net in zip(T,change.sum(0))})
        assert (item['V'],item['X'])==QUOTAS[ds]
        table.append(item)
    e,s,_=setup(b,SELECT)
    a=dict(old=paired(pred-before,b['group']),scores=prior,by_subset={k[5:]:bootstrap((pred-b['ref'])[z],b['group'][z]) for k,z in b.items() if k.startswith('mask_')})
    a['X_city']=dict(eligible=int((el&e.city).sum()),chosen=int((mx&e.city).sum()))
    a['conflict_gain']={}
    for tag,mask in [('zero',s['k'].mean(1)<1.e-9),('low',(s['k'].mean(1)>=1.e-9)&(s['k'].mean(1)<.1)),('high',s['k'].mean(1)>=.1)]:
        a['conflict_gain'][tag]=dict(n=int(mask.sum()),net=(pred-before)[mask].sum(0).tolist())
    print(ds,'proper',[(key,*[round(prior[key][m],4) for m in ['V_log','X_log','posterior_rps']]) for key in ('previous','geometry','observation')],flush=True)
    for r in table:
        if r['policy'] in ['previous','observation','selected','no_SL','no_DST','no_echo','no_update','myopic','no_conflict_transfer']:
            print(r['policy'],[r[f'net_{t}'] for t in T],round(r['mean_pp'],3),r['swaps_V'],r['swaps_X'])
    with gzip.open(HERE4/(ds+'_calls.csv.gz'),'wt') as f:
        writer=csv.writer(f)
        writer.writerow(['id','group','V','X','eligible','K','ignorance','V3','previous','selected'])
        for i in range(len(mv)):
            writer.writerow([b['ids'][i],b['group'][i],int(mv[i]),int(mx[i]),int(el[i]),s['k'][i].mean(),s['u'][i].mean(),
                             *[''.join(map(str,h)) for h in (b['ref'][i],before[i],pred[i])]])
    return table,a

if __name__=='__main__':
    data_out={}
    results=[]
    for ds in [DEV]+TEST:
        b=data(ds)
        r,data_out[ds]=diagnose(ds,b,alternatives(ds,b,controls()))
        results.extend(r)
    output('comparison.csv',results)
    put('audit.json',data_out)

