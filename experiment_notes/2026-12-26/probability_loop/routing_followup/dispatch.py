"""Streaming 7B/32B control for the exploratory supported_90_fixed policy.

Inputs are [latitude, longitude, country, city, geocode_source]. The callback
is only called for selected branches. There is no reader for ground truth.
"""
from pathlib import Path
import math
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[4]/'cvhci/geo_pipeline'))
from select_anchor_gate import CITY_LEVEL, haversine, medoid, point
from country_aliases import _ALIAS_TO_CANONICAL

EPS=1e-5
STREETS={'street_bare','street_country_qualified'}
EMPTY=(None,None,None,None,None)

def xy(p):
    return point({'lat':p[0],'lon':p[1]},'lat','lon')

def country(p):
    name=(p[2] or '').lower().strip()
    if name in ('unknown','n/a','none','null'):return ''
    return _ALIAS_TO_CANONICAL.get(name,name)

def d(a,b):
    if not xy(a) or not xy(b):return math.inf
    return haversine(*xy(a),*xy(b))

def center(items):
    ps=[xy(p) for p in items if xy(p)]
    if not ps:return EMPTY
    best=medoid(ps)
    return next(p for p in items if xy(p)==best)

def spread(coords):
    a=center(coords)
    return sum(min(d(a,c),20040.) for c in coords)/len(coords)

def choose_hierarchy(direct_sets,ties,fraction=.9):
    if len(direct_sets)!=len(ties) or not 0<=fraction<=1:
        raise ValueError('Mismatch in tie keys or invalid fraction')
    ids=sorted(range(len(ties)),key=lambda i:(spread(direct_sets[i]),ties[i]))
    return set(ids[:round(len(ids)*fraction)])

def upper_bound(points,candidate):
    # All medoids after <=1 additional valid point obey this bound.
    items=[t for t in points if xy(t)]
    out=math.inf
    for p in items:
        total=0.
        for k,r in enumerate(sorted(d(p,q) for q in items),1):
            total+=r
            den=2*k-len(items)-1
            if den>0:
                out=min(out,d(candidate,p)+2*total/den)
    return out+EPS

def locate(coords,g,use_v,request):
    """Return one coordinate pair. V and X return one record each, N returns five."""
    if len(coords)!=6:raise ValueError('Expected one greedy and five sampled coordinates')
    a=center(coords)
    v=request('V') if use_v else EMPTY
    city=g[4] in CITY_LEVEL
    ag=d(a,g)
    av=d(a,v)
    need_n=(ag>=1250-EPS and bool(xy(g))) if xy(a) else not xy(g)
    names=request('N') if need_n else []
    if need_n and len(names)!=5:raise ValueError('Expected five sampled geocodes')
    m=center(names)
    consensus=(sum(d(m,n)<=750 for n in names)>=3 and d(g,m)<=750)
    if not xy(a):return xy(g) or xy(m)
    backed=(city and d(v,g)<=100) or sum(d(v,p)<=100 for p in coords)>=2
    street=v[4] in STREETS
    need_x=(av>200 or (city and ag>1000)) and not (consensus and d(a,m)>2000)
    if street and backed and av<=500 and ag<1000:need_x=False
    if need_x and street and backed and 200<av<=500:
        seen=list(coords)+[v]
        if upper_bound(seen,v)<500 and (not xy(g) or (ag<1250-EPS and upper_bound(seen,g)<1250)):
            need_x=False
    x=request('X') if need_x else EMPTY
    h=center([*coords,x,v])
    b=h if d(a,h)>25 and d(x,h)<750 else a
    result=g if city and d(g,b)<=500 else b
    if d(x,b)<=200:result=x
    if d(v,b)<=200:result=v
    if city and d(g,x)<=500 and d(g,b)>1000 and d(x,b)>1000:result=x
    if street and 200<d(v,b)<=500 and (backed or d(v,x)<=100):result=v
    if consensus and d(b,m)>2000:
        if any(n[4] in CITY_LEVEL and d(m,n)<1e-6 for n in names):
            return xy(m)
        candidates=[(v,False),(x,True),(g,False)]+[(p,True) for p in coords]+[(p,False) for p in names]
        for p,is_coord in candidates:
            if not (is_coord or p[4] in CITY_LEVEL or p[4] in STREETS):continue
            if country(m) and country(p)==country(m) and d(p,m)<=1250:
                return xy(p)
    return xy(result)

