"""Spatial evidence for and against replacing a coordinate by a broad location."""
from lookahead import *
from dispatch import center,xy,d,CITY_LEVEL,STREETS
from functools import lru_cache

def name_features(pts,g,names):
    a=center(pts)
    m=center(names)
    city=any(t[4] in CITY_LEVEL and d(m,t)<1e-6 for t in names)
    a_votes=sum(d(a,t)<=750 for t in pts)
    m_votes=sum(d(m,t)<=750 for t in names)
    region=sum(d(m,t)<=2500 for t in pts)
    close=sum(d(a,t)<=200 for t in pts)
    return (city,a_votes,m_votes,region,close, d(a,m), d(g,m),
           sum(t[4] in CITY_LEVEL and d(m,t)<=750 for t in names),
           sum(d(a,t)<=750 for t in names),sum(d(m,t)<=750 for t in pts))

@lru_cache(maxsize=3)
def evidence_bank(ds):
    b=data(ds)
    rows=archive().data[ds]['rows']
    assert [r['id'] for r in rows]==b['ids'].tolist()
    a=np.zeros((len(rows),10))
    for j in np.flatnonzero(b['refn']):
        r=rows[j]
        a[j]=name_features([r['B'],*r['C']],r['G'],r['N'])
    city,av,mv,region,close,am,gm,cities,agree,support=a.T
    con=(am>2000)&(gm<=750)&(mv>=3)&b['refn']
    return dict(con=con,city=city.astype(bool),av=av,mv=mv,region=region,close=close,am=am,
                gm=gm,cities=cities,agree=agree,support=support)

def diagnose(ds):
    b=data(ds)
    f=evidence_bank(ds)
    r=info(ds,b,names(ds,b),LOOKAHEAD)[-1]
    v,x,el=r
    h=hits(b,v,x)
    con=f['con']
    assert not (x&con).any()
    assert np.array_equal(~b['eligible'][:,0]&b['a_valid'],con&b['a_valid'])
    d=b['a_hit']-h
    rows=[]
    for category,valid in [('coarse',con&~f['city']),('precise',con&f['city'])]:
        checks=dict(all=True,local=f['av']>=4,weak=f['mv']==3,unanimous=f['mv']==5,none=f['cities']==0,
                    conflict=f['agree']>0,direct=f['support']==0,far=f['region']==0,near=f['region']>=1,
                    inside=f['am']<=2500,tight=f['close']>=3,street=v&b['v_street']&(b['av']<=200),
                    hierarchy=v&(b['av']<=750),balanced=f['av']>=f['mv'],strong=f['av']>f['mv'])
        for key,m in checks.items():
            z=valid&m
            rows.append(dict(ds=ds,case=category,rule=key,n=int(z.sum()),**{str(t):int(k) for t,k in zip(T,d[z].sum(0))}))
    return rows

if __name__=='__main__':
    rows=[diagnose(ds) for ds in [DEV]+TEST]
    dump_csv('regional.csv',sum(rows,[]))
    for group in zip(*rows):
        print(group[0]['case'],group[0]['rule'],*[','.join(str(r[str(t)]) for t in T) for r in group])
