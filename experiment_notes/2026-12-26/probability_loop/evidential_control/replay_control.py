"""Separate acquisition from evaluation. No project code or stored V3 outputs are changed."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
PARENT=HERE.parent/'routing_followup'
sys.path.insert(0,str(PARENT))
import staged
from staged import (ROOT,Reader,DEV,TEST,lock,sha,init,meta,paired,pp,by_radius,
                     C,G,V,X,N,Q,B,T,np,json,gzip,csv,sys,gc,prepare,recalc,baseline,hidden)
from policy import Evidence,plan,first,second,allocate

def write(name,rows):
    with (HERE/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

def dump(name,d):
    (HERE/name).write_text(json.dumps(d,indent=2,allow_nan=False))

def cache(s,reader):
    group,masks=meta(s,reader)
    yes=np.ones(s.n,bool)
    no=~yes
    # Neither hierarchy, 32B nor the name samples are available to the first policy.
    t=hidden(s,{V:yes,X:yes,**{j:yes for j in N}})
    dist=t.distcols(t.A,C)
    geo=t.d(t.A,G)
    city=t.city[:,G]
    del t
    refx,refn=baseline(s)
    eligible=[]
    idx=[]
    for mv in [no,yes]:
        need,options=prepare(s,mv)
        assert np.array_equal(need,refn)
        eligible.append(options['supported'])
        for mx in [no,yes]:
            j=recalc(s,mv,mx,need)[0]
            idx.append(j)
    # Observation is the outcome of V and the supported stop gate. A missing V
    # is unresolved, a valid V over 750 km from the anchor is distant.
    obs=np.where(~eligible[1],0,np.where(s.valid(V)&(s.d(V,s.A)>750),2,1))
    idx=np.stack(idx,axis=1)
    step=np.nan_to_num(s.steps,nan=0.).sum(1)
    bank=dict(dist=dist,geo=geo,city=city,tie=s.tie,eligible=np.stack(eligible,axis=1),obs=obs,
              hit=s.H[s.i[:,None],idx].astype('i1'),idx=idx,ref=s.h0.astype('i1'),ids=s.ids,group=group,
              refx=refx,refn=refn,step=step,missing=np.isnan(s.steps).any(1),**{'mask_'+k:v for k,v in masks.items()})
    assert all(v.dtype!=object for v in bank.values())
    np.savez_compressed(HERE/(s.tag+'_cache.npz'),**bank)
    check(s.tag,bank)

def load(ds):
    with np.load(HERE/(ds+'_cache.npz'),allow_pickle=False) as t:return dict(t)

def evidence(b):
    return Evidence(b['dist'],b['geo'],b['city'],b['tie'])

def route(b,policy,vfrac,xfrac,mode='full',mv=None):
    e=evidence(b)
    if mv is None:mv=first(e,policy,vfrac)
    eligible=np.where(mv,b['eligible'][:,1],b['eligible'][:,0])
    obs=np.where(mv,b['obs'],-1)
    mx,after,priority=second(e,policy,mv,obs,eligible,xfrac,mode)
    return mv,mx,eligible,after,priority

def hits(b,mv,mx,*args):
    return b['hit'][np.arange(len(mv)),2*mv+mx]

def check(ds,b):
    # The previous 90% budget result must be exactly recoverable.
    with gzip.open(PARENT/(ds+'_staged.csv.gz'),'rt') as f:r=list(csv.DictReader(f))
    assert [row['id'] for row in r]==b['ids'].tolist()
    rt=route(b,plan(evidence(b),'spread'),.90,1.,'spread')
    for key,p in zip(('V','X'),rt[:2]):
        assert np.array_equal(p,[int(row['supported_90_fixed_'+key]) for row in r])
    assert np.array_equal(hits(b,*rt),np.array([list(map(int,row['supported_90_fixed_hits'])) for row in r]))
    print(ds,len(r),'reference recovered. Missing step fields',b['missing'].sum(),flush=True)

def row(ds,b,name,r):
    mv,mx,elig=r[:3]
    h=hits(b,*r)
    delta=h-b['ref']
    net=delta.sum(0)
    ans=dict(dataset=ds,policy=name,n=len(mv),V=int(mv.sum()),X=int(mx.sum()),eligible_X=int(elig.sum()),
             saved_V=int((~mv).sum()),saved_X=int(b['refx'].sum()-mx.sum()),
             N_blocks=int(b['refn'].sum()),steps_saved=int(b['step'][~mv].sum()),
             strict=int((net>0).all()),min_net=int(net.min()),mean_pp=pp(delta))
    for k,v in [('net',net.tolist()),('accuracy',by_radius(h))]:
        ans.update({f'{k}_{t}':x for t,x in zip(T,v)})
    return ans

def dev():
    b=load(DEV)
    table=[]
    for geometry in ['linear','coarse','multi']:
        for mode in ['full','support','myopic','spread','entropy']:
            q=plan(evidence(b),mode,geometry)
            for v in [.80,.85,.90,.95]:
                for x in [.9,.95,.98,1.]:
                    route0=route(b,q,v,x,mode)
                    table.append(row(DEV,b,f'{geometry}_{mode}_{v}_{x}',route0))
    write('dev.csv',table)
    for g in ['linear','coarse','multi']:
        for r in table:
            if r['policy'].startswith(g+'_full_') and '_0.9_' in r['policy']:
                print(r['policy'],r['saved_X'],r['min_net'],round(r['mean_pp'],3),[r['net_'+str(t)] for t in T])
if __name__=='__main__':
    assert __debug__ and json.loads((ROOT/'locked.json').read_text())==lock()
    reader=Reader()
    for ds in [DEV]+TEST:
        if ds not in sys.argv and 'all' not in sys.argv:continue
        s=init(reader.split(ds))
        cache(s,reader)
        del s
        gc.collect()
        if ds==DEV:dev()

