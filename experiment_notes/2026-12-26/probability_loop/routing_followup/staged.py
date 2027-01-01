"""Early commitment to a supported hierarchy result, before anchor expansion."""
from lazy import (ROOT,HERE,Reader,DEV,TEST,lock,sha,init,meta,paired,pp,by_radius,write_csv,
                  prior_and_score,rank,C,G,V,X,N,Q,B,T,np,json,gzip,csv,sys,gc,copy,
                  earlier,stripped,medfast,scale,hidden,baseline,need_names,certify_v,anchor)

def prepare(s,use_v):
    # Stage 1. Six coordinates and G have already been obtained. Reveal V only on assigned rows.
    # N is only available when standard V3 could need it. Never read X here.
    need=need_names(s,s.A)
    t=hidden(s,{V:~use_v,X:np.ones(s.n,bool),**{j:~need for j in N}})
    x,n=baseline(t)
    assert np.array_equal(n,need)
    # The V3 eligibility test has no access to X. Tighten it if even the expanded rule is forced.
    forced=certify_v(t)
    trusted=(t.street[:,V]&t.valid(V)&(t.d(t.A,V)<=500)&
             (((t.d(V,G)<=100)&t.city[:,G])|(t.supports(V,C,100)>=2))&
             (t.d(t.A,G)<1000.))
    return n,{'v3':x&~forced,'supported':x&~forced&~trusted}

def recalc(s,mv,mx,mn):
    # All unused sampler outputs are redacted before computing either anchor or refinement.
    t=hidden(s,{V:~mv,X:~mx,**{j:~mn for j in N}})
    j=earlier(t)
    return j,need_names(t,anchor(t))

def run(s,reader):
    group,masks=meta(s,reader)
    score=prior_and_score(s)[1]['tight']
    base_x,base_n=baseline(s)
    full=earlier(s)
    table=[]
    reports={}
    keys=[]
    saved=[]
    for budget in (90,100):
        mv=rank(score,budget/100,s.tie)
        mn,policy=prepare(s,mv)
        assert np.array_equal(mn,base_n)
        for label,mx in policy.items():
            first,later=recalc(s,mv,mx,mn)
            for extend in (False,True):
                n=mn|later if extend else mn
                j=recalc(s,mv,mx,n)[0] if extend else first
                name=f'{label}_{budget}_'+('union' if extend else 'fixed')
                keys.extend([name+'_'+k for k in ('V','X','N','hits')])
                h=s.hit(j).astype(int)
                saved.extend([mv.astype(int),mx.astype(int),n.astype(int),[''.join(map(str,row)) for row in h]])
                delta=h-s.h0
                reports[name]={m:paired(delta[mask],group[mask]) for m,mask in masks.items()}
                r=dict(dataset=s.tag,name=name,n=s.n,V=int(mv.sum()),X=int(mx.sum()),N=int(n.sum()),
                       delta_V=int(mv.sum()-s.n),delta_X=int(mx.sum()-base_x.sum()),delta_N=int(n.sum()-base_n.sum()),
                       all5=int((delta.sum(0)>0).all()),vs_V3=pp(delta),vs_full_reanchor=pp(h-s.hit(full)),
                       vs_direct=pp(h-s.H[:,B]))
                for k,v in [('accuracy',by_radius(h)),('net_V3',delta.sum(0).tolist())]:
                    r.update({f'{k}_{t}':x for t,x in zip(T,v)})
                table.append(r)
                print(s.tag,name,r['delta_V'],r['delta_X'],r['delta_N'],delta.sum(0),round(pp(delta),3),flush=True)
    with gzip.open(HERE/(s.tag+'_staged.csv.gz'),'wt') as f:
        writer=csv.writer(f)
        writer.writerow(['id','group',*keys])
        writer.writerows(zip(s.ids,group,*saved))
    return table,reports

def record():
    return dict(code=sha(__file__),lazy=sha(HERE/'lazy.py'),parent=sha(HERE/'joint_lock.json'),
        motivation='90% post-hoc V budget needed more X than lazy V3. Re-use V3 eligibility before expansion.',
        primary='v3_90_fixed. Only use additional names if they were eligible under V3 at the original anchor.',
        secondary='100%, supported street early stop, allowing new name eligibility after re-anchoring.',
        scope='Previously inspected archives, no unseen test. N means a block of five calls.')

if __name__=='__main__':
    dest=HERE/'staged_lock.json'
    if sys.argv[1:]==['freeze']:
        with dest.open('x') as out:json.dump(record(),out,indent=2)
        sys.exit(0)
    assert __debug__ and json.loads(dest.read_text())==record()
    assert json.loads((ROOT/'locked.json').read_text())==lock()
    reader=Reader()
    values={}
    table=[]
    for ds in [DEV]+TEST:
        s=init(reader.split(ds))
        rows,values[ds]=run(s,reader)
        table.extend(rows)
        del s
        gc.collect()
    write_csv('staged.csv',table)
    (HERE/'staged.json').write_text(json.dumps(values,indent=2,allow_nan=False))

