"""Static GeoNames lookup for each individual 7B reply. Apply purchase mask on read."""
from locked35 import *
from sphere import embed
from scipy.spatial import cKDTree
from collections import defaultdict
from gaz import place
LEX=DATA/'geo37'
def build():
    import geonamescache,pycountry
    assert geonamescache.__version__=='3.0.0'
    gc=geonamescache.GeonamesCache(min_city_population=1000)
    cities=list(gc.get_cities().values())
    coords=np.array([[r['latitude'],r['longitude']] for r in cities])
    iso=np.array([r['countrycode'] for r in cities])
    country_codes={country([None,None,x]):r.alpha_2 for r in pycountry.countries for x in [r.name,getattr(r,'common_name',r.name),getattr(r,'official_name',r.name)]}
    country_codes.update({country([None,None,item['name']]):key for key,item in gc.get_countries().items()})
    index=defaultdict(list)
    for j,c in enumerate(cities):
        for text in {place(w) for w in [c['name'],*c['alternatenames']] if w and w.isascii()}:
            if text:index[text,c['countrycode']].append(j)
    tree=cKDTree(embed(coords))
    @lru_cache(maxsize=None)
    def lookup(w,cc):
        items=index.get((w,cc))
        if not items:return -1
        ranked=sorted(items,key=lambda j:-cities[j]['population'])
        top=ranked[0]
        if len(ranked)==1:return top
        strongest=cities[top]['population']
        if strongest>=5*cities[ranked[1]]['population']:return top
        if np.max(geo(coords[top],coords[ranked]))<100:return top
        return -1
    LEX.mkdir(exist_ok=True)
    data=json.load(gzip.open(ref.ROOT.parent/'geo_research_dec26'/'replay.json.gz'))
    for ds in ALL[:3]:
        b=cohort7(ds)
        raw=data['yfcc26k' if ds=='complete' else ds]['rows']
        bytie={r['tie']:[r['B'],*r['C'],r['G'],r['V'],EMPTY,*r['N']] for r in raw}
        codes=np.array([[country_codes.get(country(p),'') for p in bytie[t]] for t in b.tie])
        words=geoinfo(ds).named
        indices=np.array([[lookup(w,cc) for w,cc in zip(row,ccs)] for row,ccs in zip(words,codes)])
        places=np.where((indices>=0)[:,:,None],coords[indices],np.nan)
        d,idx=tree.query(embed(np.nan_to_num(b.P)),k=8)
        match=iso[idx]==codes[:,:,None]
        valid=np.isfinite(b.P[:,:,0])&(codes!='')
        pos=np.where(valid,match.mean(2),np.nan)
        dist=np.where(valid,6371*d[:,:,0],np.nan)
        assert not valid[:,8].any()
        np.savez_compressed(LEX/(ds+'.npz'),tie=b.tie,places=places,pos=pos,dist=dist)
        print(ds,len(b.i),np.round((indices[:,:6]>=0).mean(),3),np.round((pos[:,:6]==0).mean(),3),flush=True)
@lru_cache(maxsize=3)
def database37(tag):
    with np.load(LEX/(tag+'.npz')) as z:
        return SimpleNamespace(**dict(z))
def access37(ds,b,s):
    db=database37(ds if ds in DEV[:2] else 'complete')
    j=np.argsort(db.tie)[np.searchsorted(np.sort(db.tie),b.tie)]
    assert np.array_equal(b.tie,db.tie[j])
    return SimpleNamespace(pos=np.where(s.ok,db.pos[j],np.nan),dist=np.where(s.ok,db.dist[j],np.nan),
        places=np.where(s.ok[:,:,None],db.places[j],np.nan))
if __name__=='__main__':build()
