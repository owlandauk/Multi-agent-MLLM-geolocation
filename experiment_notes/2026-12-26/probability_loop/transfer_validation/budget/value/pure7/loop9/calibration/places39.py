"""Resolve only the hierarchy reply's city alternatives using the static GeoNames index."""
from gazetteer37 import *
from gaz import norm
LOOK39=DATA/'city39'
def compile39():
    import geonamescache,pycountry
    gc=geonamescache.GeonamesCache(min_city_population=1000)
    cities=list(gc.get_cities().values())
    coords=np.array([[r['latitude'],r['longitude']] for r in cities])
    iso=np.array([r['countrycode'] for r in cities])
    pop=np.array([r['population'] for r in cities])
    codes={country([None,None,x]):r.alpha_2 for r in pycountry.countries for x in [r.name,getattr(r,'common_name',r.name),getattr(r,'official_name',r.name)]}
    codes.update({country([None,None,item['name']]):key for key,item in gc.get_countries().items()})
    skip={place(w) for w in codes}
    ix=defaultdict(list)
    for j,c in enumerate(cities):
        for text in {place(w) for w in [c['name'],*c['alternatenames']] if w}:
            if text and text not in skip:ix[text].append(j)
    def code(text):return codes.get(country([None,None,text]),'')
    data=json.load(gzip.open(ref.ROOT.parent/'geo_research_dec26'/'replay.json.gz'))
    aux=json.load(gzip.open(ref.ROOT.parent/'geo_research_dec26'/'hypotheses.gz'))
    LOOK39.mkdir(exist_ok=True)
    for ds in ALL[:3]:
        b=cohort7(ds)
        tag='yfcc26k' if ds=='complete' else ds
        src={r['tie']:aux[tag]['rows'][r['id']] for r in data[tag]['rows']}
        pts=np.full((len(b.i),2,2),np.nan)
        weight=np.zeros((len(b.i),2))
        match=np.zeros_like(weight)
        for i,tie in enumerate(b.tie):
            row=src[tie]
            countries={code(c):p for c,p in (row[1] or []) if code(c)}
            for q,(word,p) in enumerate((row[2] or [])[:2]):
                if not word:continue
                choices=ix.get(place(word))
                if not choices:continue
                exact=code(word.split(',')[-1]) if ',' in word else ''
                targets={exact:1.} if exact else countries
                local=[j for j in choices if iso[j] in targets]
                order=sorted(local or choices,key=lambda j:-pop[j]*targets.get(iso[j],1.))
                j=order[0]
                if not local and pop[j]<100000:continue
                if len(order)>1 and pop[j]<3*pop[order[1]] and geo(coords[j],coords[order[1]])>200:continue
                pts[i,q]=coords[j]
                match[i,q]=countries.get(iso[j],0)
                weight[i,q]=p
        np.savez_compressed(LOOK39/(ds+'.npz'),tie=b.tie,pts=pts,weight=weight,match=match)
@lru_cache(maxsize=3)
def bank39(tag):
    with np.load(LOOK39/(tag+'.npz')) as z:return SimpleNamespace(**dict(z))
def read39(ds,b,s):
    db=bank39(ds if ds in DEV[:2] else 'complete')
    j=np.argsort(db.tie)[np.searchsorted(np.sort(db.tie),b.tie)]
    assert np.array_equal(b.tie,db.tie[j])
    return np.where(s.v[:,None,None],db.pts[j],np.nan),np.where(s.v[:,None],db.weight[j],0.),np.where(s.v[:,None],db.match[j],0.)
if __name__=='__main__':compile39()
