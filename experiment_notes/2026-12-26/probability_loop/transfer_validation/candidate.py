"""Exploratory postprocessing only. Inputs contain exactly the paid outputs.
A skipped V or X is None. A failed acquired action is a record with null coordinates.
Pass only the names actually requested, otherwise an empty list.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'routing_followup'))
from dispatch import CITY_LEVEL,STREETS,EMPTY,d,center,xy,country

def decide(direct,g,names=(),hierarchy=None,verifier=None):
    if len(direct)!=6 or len(names) not in (0,5):
        raise ValueError('Expected six direct coordinates and zero or five paid names')
    a=center(direct)
    m=center(names)
    if not xy(a):return xy(g) or xy(m)
    av=sum(d(a,p)<=750 for p in direct)
    mv=sum(d(m,p)<=750 for p in names)
    con=mv>=3 and d(g,m)<=750 and d(a,m)>2000
    v=hierarchy if hierarchy is not None else EMPTY
    x=verifier if verifier is not None else EMPTY
    if con:
        if v[4] in STREETS and d(a,v)<=200:return xy(v)
        if av>=4 and av>=mv:return xy(a)
        if hierarchy is None:return xy(m)

    def winner(v):
        h=center([*direct,x,v])
        b=h if d(a,h)>25 and d(x,h)<750 else a
        if mv>=3 and d(g,m)<=750 and d(b,m)>2000:
            if any(n[4] in CITY_LEVEL and d(m,n)<1.e-6 for n in names):return m
            for point in (v,x,g,*direct,*names):
                if point is not x and not any(point is c for c in direct) and point[4] not in CITY_LEVEL|STREETS:
                    continue
                if country(m) and country(m)==country(point) and d(m,point)<=1250:return point
        city=g[4] in CITY_LEVEL
        backed=(city and d(v,g)<=100) or sum(d(v,p)<=100 for p in direct)>=2
        out=g if city and d(g,b)<=500 else b
        if d(x,b)<=200:out=x
        if d(v,b)<=200:out=v
        if city and d(g,x)<=500 and d(g,b)>1000 and d(x,b)>1000:out=x
        if v[4] in STREETS and 200<d(v,b)<=500 and (backed or d(v,x)<=100):out=v
        return out
    z=winner(v)
    # Avoid turning a country or continent centroid into a precise override.
    if z is v and v[4] not in CITY_LEVEL|STREETS:
        if con:return xy(m)
        z=winner(EMPTY)
    return xy(z)
