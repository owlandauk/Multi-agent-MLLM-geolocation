from sample import *
from collections import defaultdict, Counter
import unicodedata,re
from scipy.spatial.distance import cdist

def norm(t):
    return re.sub('[^a-z0-9]+','',unicodedata.normalize("NFKD",t.lower()))
def place(t):
    t=norm((t or '').split(',')[0])
    t={'newyorkcity':'newyork','nyc':'newyork','washingtondc':'washington','saintpetersburg':'stpetersburg'}.get(t,t)
    if len(t)<3 or any(k in t for k in ('unspec','unknown','cannot','notident','undeterm','unidentified','notclear','notdetermin')):return ''
    return t

def build():
    parent=ref.ROOT.parent/'geo_research_dec26'
    aux=json.load(gzip.open(parent/'hypotheses.gz'));data=json.load(gzip.open(parent/'replay.json.gz'))
    gaz=defaultdict(Counter)
    cities=defaultdict(set)
    # Index the previously geocoded G city names only. No N/V response is indexed.
    # Each cohort uses only its own G queries.
    for name in (*ALL,'original'):
        ds=name if name in ALL[:2] else 'yfcc26k'
        src={row['tie']:row for row in data[ds]['rows']}
        b=cohort7(name)
        gaz.clear();cities.clear()
        for tie in b.tie:
            g=src[tie]['G']
            p=place(g[3]);c=country(g)
            if p and c and p!=norm(c) and g[4] in CITY_LEVEL and xy(g):
                gaz[p,c][xy(g)]+=1; cities[p].add(c)
        def locate(p,c):
            if not p or not c or (p,c) not in gaz:return [np.nan]*2
            options=gaz[p,c]
            top=options.most_common(1)[0][0]
            near=sum(q for pos,q in options.items() if haversine(*top,*pos)<=100)
            return top if near>=.7*sum(options.values()) else [np.nan]*2
        keys=[];conf=[];alts=[];pts=[];named=[];cc=[];kind=[]
        for tie in b.tie:
            r=src[tie];z=aux[ds]['rows'][r['id']]
            base=[r['B'],*r['C'],r['G'],r['V'],EMPTY,*r['N']]
            names=[place(o[3]) for o in base]
            countries=[country(o) for o in base]
            a=[country([None,None,c]) for c,w in (z[1] or []) if c]
            h={country([None,None,c]):v for c,v in z[0].items()}
            extras=[place(t) for t,_ in (z[2] or [])]+['','']
            proposals=[names[7],extras[0],extras[1]]
            def guess(p):
                for c in [countries[7],*a]:
                    if (p,c) in gaz:return c
                if len(cities[p])==1:return next(iter(cities[p]))
                return ''
            clist=[guess(p) for p in proposals]
            points=[locate(p,c) for p,c in zip(proposals,clist)]
            named.append([p and p!=norm(c) and p or '' for p,c in zip(names,countries)])
            keys.append(proposals)
            pts.append(points)
            cc.append(clist)
            kind.append(r['V'][4] or '')
            conf.append([h.get(c,0) for c in clist])
            alts.append([[float(c in a),float(bool(a) and c==a[0])] for c in countries])
        np.savez_compressed(DATA/(name+'_gaz.npz'),tie=b.tie,named=named,keys=keys,pts=pts,country=cc,kind=kind,conf=conf,alts=alts)
        print(name,len(gaz),flush=True)

def geo(a,b):
    phi,lam=np.moveaxis(np.radians(a),-1,0)
    phi2,lam2=np.moveaxis(np.radians(b),-1,0)
    h=np.sin(.5*(phi-phi2))**2+np.cos(phi)*np.cos(phi2)*np.sin(.5*(lam-lam2))**2
    return 12742*np.arcsin(np.sqrt(np.clip(h,0,1)))
@lru_cache(maxsize=6)
def geoinfo(name):
    b=cohort7(name)
    ds=name
    with np.load(DATA/(ds+'_gaz.npz')) as x:
        j=np.argsort(x['tie'])[np.searchsorted(np.sort(x['tie']),b.tie)]
        return SimpleNamespace(**{k:x[k][j] for k in x})
if __name__=='__main__':build()
