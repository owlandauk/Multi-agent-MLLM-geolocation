"""Acquire the already budgeted name probes before V. Only valid predictions vote."""
from opinion_transfer import *
from dispatch import CITY_LEVEL

def extra(ds,b):
    # Rebuild from predicted coordinates only. N can be called before V or X.
    rows=archive().data[ds]['rows']
    assert [a['id'] for a in rows]==b['ids'].tolist()
    av=[]; gv=[]; support=[]; counts=[]
    for i,a in enumerate(rows):
        if not b['refn'][i]:
            av.append(0);gv.append(0);support.append(False);counts.append(0)
            continue
        direct=[a['B'],*a['C']]
        anchor=direct[b['anchor_col'][i]]
        aa=[d(anchor,t) for t in a['N']]
        gg=[d(a['G'],t) for t in a['N']]
        av.append(sum(x<750 for x in aa))
        gv.append(sum(x<750 for x in gg))
        counts.append(sum(x<1e5 for x in aa))
        support.append(any(t[4] in CITY_LEVEL and y<=200 for t,y in zip(a['N'],gg)))
    return dict(na=np.array(av),ng=np.array(gv),near=np.array(support),nn=np.array(counts))

def criteria(b,nm):
    n=b['refn']
    a,g,m=nm['na'],nm['ng'],nm['near']
    return dict(unconfirmed=n&(g==0), no_city=n&~m, closer=n&(a>g),
                tied=n&(a>=g), weak=n&(g<2), prompt=n, corroborated=n&(g>=2))

def study(ds):
    b=data(ds)
    nm=extra(ds,b)
    ind=criteria(b,nm)
    core=route_info(ds,b,Variant())
    protected=route_info(ds,b,Variant(protect='posterior'))
    q,off,on=core[:3]
    rows=[]
    def record(label,v,policy):
        r=schedule_scores(ds,b,v,off,policy)[-1]
        z=summary(ds,b,r)
        rows.append(dict(ds=ds,policy=label,pp=z['pp'],**{str(t):x for t,x in zip(T,z['net'])}))
    for tag,mask in ind.items():
        record('protect_'+tag,q,np.where(mask,protected[2],on))
        record('boost_'+tag,q+.05*mask,on)
        record('cut_'+tag,q-.05*mask,on)
    record('forced',q-1.*(~b['eligible'][:,0]),on)
    record('signed',q+.02*(nm['na']-nm['ng']),on)
    record('rescue',q+.02*(nm['ng']-nm['na']),on)
    return rows

if __name__=='__main__':
    rows=[study(ds) for ds in [DEV]+TEST]
    dump_csv('names.csv',sum(rows,[]))
    for group in zip(*rows):
        print(group[0]['policy'],*[','.join(str(r[str(t)]) for t in T) for r in group])
