"""Follow-up after seeing the transfer failures. All these comparisons are exploratory."""
from evaluate_loop import *

def guarded(s):
    out={}
    a=medfast(s,C+[X,V])
    b=np.where((s.d(s.A,a)>25)&(s.d(a,X)<750),a,s.A)
    previous=scale(s,b,rule='redirect',fine=500)
    out['previous']=previous
    for use_x in (False,True):
        groups=groups_for([],use_x,True)
        tag='multi' if use_x else 'solo'
        src=s.original(x=use_x)
        begin=scale(s,s.A,x=use_x,rule='city',fine=500)
        h=mbr(s,C,'soft')
        if use_x:
            h=combine(s,s.A,h,groups,'sl',False,'soft')
            prop=scale(s,h,x=True,rule='city',fine=500)
        else:
            local=scale(s,mbr(s,C,'regional'),x=False,rule='city',fine=500)
            p=combine(s,begin,local,groups,'sl')
            pooled=scale(s,best(s,global_vote(s,groups,'soft',False),C),x=False,rule='city',fine=500)
            p=combine(s,p,pooled,groups,'sl')
            r=combine(s,p,scale(s,s.A,x=False,rule='off',fine=500),groups,'sl',True)
            prop=np.where((s.d(V,r)<750)&s.street[:,V]&((s.supports(V,C,200)>=2)|(s.city[:,G]&(s.d(V,G)<200))),V,r)
        ref=json.loads((ROOT/(s.tag+'_audit.json')).read_text())['results']['v3_inputs' if use_x else 'solo7']
        assert summary(s,prop)['net']==ref['net']
        candidates={'gate':src}
        if use_x:candidates['previous']=previous
        else:
            h=medfast(s,C+[V])
            a=np.where((s.d(h,s.A)>25)&(s.d(h,G)<750),h,s.A)
            candidates['previous']=scale(s,a,x=False,rule='redirect',fine=500)
        for label,old in candidates.items():
            for r in (200,750,2500):
                p=np.where((s.d(old,prop)<=r)|~s.valid(old),prop,old)
                out[f'{tag}_{label}_{r}']=p
            # A change in the 750 km region needs corroboration by a different source.
            preferred=(s.d(V,prop)<=200)&s.street[:,V] | ((s.d(G,prop)<=200)&s.city[:,G])
            if use_x:preferred|=s.d(X,prop)<=200
            p=np.where((s.d(old,prop)<=750)|preferred|~s.valid(old),prop,old)
            out[f'{tag}_{label}_supported']=p
            # An alternative at city scale can replace a result with no coordinate near it.
            near=combine(s,old,prop,groups,'yager',aux=True,kernel='soft')
            out[f'{tag}_{label}_evidence']=np.where(s.d(old,prop)<=750,prop,near)
    return out

def runone(s,reader):
    out=guarded(s)
    r=recap(s,out)
    group,masks=meta(s,reader)
    info={}
    for m,mask in masks.items():
        info[m]={k:paired((s.hit(v).astype(int)-s.h0)[mask],group[mask]) for k,v in out.items()}
    keys={track:max([k for k in r if k.startswith(track+'_')],key=lambda k:(min(r[k]['net']),sum(r[k]['net']))) for track in ('solo','multi')}
    if s.tag==DEV:
        record={'code':sha(__file__),'earlier':sha(ROOT/'locked.json'),'choices':keys,
                'status':'after seeing three earlier rounds and previous, no independent test claim'}
        f=ROOT/'followup.json'
        if f.exists():assert record==json.loads(f.read_text())
        else:dump(f.name,record)
    keys=json.loads((ROOT/'followup.json').read_text())['choices']
    dump(s.tag+'_guard.json',dict(selected=keys,results=r,contrast=info))
    print(s.tag,keys,[(k,r[k]['net']) for k in keys.values()],flush=True)
    show(r)

if __name__=='__main__':
    reader=Reader()
    for ds in [DEV]+TEST:
        runone(init(reader.split(ds)),reader)
        gc.collect()

