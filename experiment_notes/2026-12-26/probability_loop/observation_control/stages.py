"""Post-transfer diagnostics. Keep first-stage ranks separate from last-call scores."""
from conflict import *

def first_options(b):
    e,s,new=setup(b,SELECT)
    old=setup(b,OLD_CONFIG)[2]
    fixed=setup(b,controls()['no_echo'])[2]
    committed=setup(b,controls()['no_SL'])[2]
    # At high conflict, prefer acquiring V. Without city evidence test the fixed channel.
    return dict(previous=old,selected=new,fixed=fixed,committed=committed,
                mix=(fixed+new)/2,city_echo=np.where(e.city,new,fixed),
                noncity_echo=np.where(e.city,fixed,new),
                direct=setup(b,controls()['direct_conflict'])[2])

def last_options(b,mv):
    e,s,q=setup(b,SELECT)
    r=paid_response(b,mv)
    p=update_stage(e,s,mv,r,SELECT['channel'])
    f=signals(e,s,mv,r,p)
    new=x_value(p,s['lx'])
    fixed=x_value(p,np.broadcast_to(LX,s['lx'].shape))
    eo,so,_=setup(b,OLD_CONFIG)
    prev=x_value(update_stage(eo,so,mv,r,'old'),so['lx'])
    costs=dict(previous=prev,selected=new,fixed=fixed,novel=fixed-.2*f['novel'],
               clash=fixed-.2*f['V_G'],avoid=fixed-.2*f['any'],
               seek=fixed+.2*f['any'],revision=fixed+.2*f['revision'])
    assert all(np.ptp(x)<1.9 for x in costs.values())
    return {k:x+2*e.city for k,x in costs.items()}

def staged(b,quota,first,last):
    q=first_options(b)[first]
    mv=take(q,np.ones(len(q),bool),b['tie'],quota[0])
    eligible=np.where(mv,b['eligible'][:,1],b['eligible'][:,0])
    score=last_options(b,mv)[last]
    mx=take(score,eligible,b['tie'],quota[1])
    return mv,mx,eligible

def inventory(b):
    v=first_options(b)
    zeros,ones=[last_options(b,np.full(len(b['ids']),z)) for z in (False,True)]
    return {(k,l):(v[k],zeros[l],ones[l]) for k in v for l in zeros}

def by_pair(ds):
    b=data(ds)
    prev=route4(ds,b,OLD_CONFIG)
    ref=hits(b,*prev)
    qv,qx=QUOTAS[ds]
    rows=[]
    for (a,z),(v,x0,x1) in inventory(b).items():
        mv=take(v,np.ones(len(v),bool),b['tie'],qv)
        eligible=np.where(mv,b['eligible'][:,1],b['eligible'][:,0])
        mx=take(np.where(mv,x1,x0),eligible,b['tie'],qx)
        if a==z and a in ('previous','selected'):
            rt=route4(ds,b,controls()[a])
            assert np.array_equal(rt[0],mv) and np.array_equal(rt[1],mx)
        item=row(ds,b,a+'_'+z,(mv,mx,eligible))
        item.update(vs_previous=pp(hits(b,mv,mx)-ref))
        rows.append(item)
    return rows

if __name__=='__main__':
    rows=[by_pair(ds) for ds in [DEV]+TEST]
    output('stages.csv',sum(rows,[]))
    for group in zip(*rows):
        vals=[round(z['mean_pp'],3) for z in group]
        mins=[z['min_net'] for z in group]
        if all(z['vs_previous']>=0 for z in group) or group[0]['policy'] in ['selected_selected','previous_selected','selected_previous','fixed_novel','city_echo_novel','mix_novel','previous_novel','selected_novel']:
            print(group[0]['policy'],vals,mins)
