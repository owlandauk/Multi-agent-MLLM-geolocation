"""Static spatial distribution of cities for each reported country. No reference coordinates."""
from locked37 import *
from sphere import embed
from scipy.spatial import cKDTree
NATIONS=DATA/'nations41'
def build():
    import geonamescache,pycountry
    gc=geonamescache.GeonamesCache(min_city_population=1000)
    cities=list(gc.get_cities().values())
    coords=np.array([[r['latitude'],r['longitude']] for r in cities])
    iso=np.array([r['countrycode'] for r in cities])
    pop=np.array([r['population'] for r in cities],float)
    codes={country([None,None,x]):r.alpha_2 for r in pycountry.countries for x in [r.name,getattr(r,'common_name',r.name),getattr(r,'official_name',r.name)]}
    codes.update({country([None,None,item['name']]):key for key,item in gc.get_countries().items()})
    labels=np.array(['']+sorted(set(iso)))
    ids={c:j for j,c in enumerate(labels)}
    centers=np.zeros((len(labels),32,3))
    weights=np.zeros((len(labels),32,3))
    for j,key in enumerate(labels[1:],1):
        sel=np.flatnonzero(iso==key)
        if not len(sel):continue
        order=sel[np.argsort(-pop[sel])]
        # Farthest-first coverage, weighted by population; aggregate each cluster at its spherical mean.
        xyz=embed(coords[order])
        sizes=pop[order].clip(1000)
        dist=np.full(len(order),np.inf)
        chosen=0
        for k in range(min(len(order),32)):
            centers[j,k]=xyz[chosen]
            dist=np.minimum(dist,1.-xyz@xyz[chosen])
            chosen=np.argmax(dist*sizes**.25)
        q=cKDTree(centers[j,:k+1]).query(xyz)[1]
        masses=np.stack([np.ones(len(order)),np.sqrt(sizes),sizes],1)
        masses/=masses.sum(0)
        np.add.at(weights[j],q,masses)
        cent=np.zeros_like(centers[j])
        np.add.at(cent,q,xyz*masses[:,1,None])
        centers[j]=cent/np.linalg.norm(cent,axis=1,keepdims=True).clip(1.e-12)
    NATIONS.mkdir(exist_ok=True)
    np.savez_compressed(NATIONS/'lookup.npz',labels=labels,centers=centers,weights=weights)
    def code(t):return ids.get(codes.get(country([None,None,t]),''),0)
    data=json.load(gzip.open(ref.ROOT.parent/'geo_research_dec26'/'replay.json.gz'))
    aux=json.load(gzip.open(ref.ROOT.parent/'geo_research_dec26'/'hypotheses.gz'))
    for ds in ALL[:3]:
        b=cohort7(ds)
        tag='yfcc26k' if ds=='complete' else ds
        src={r['tie']:r for r in data[tag]['rows']}
        claims=np.zeros((len(b.i),14),np.int32)
        offers=np.zeros((len(b.i),2,3),np.int32)
        confidence=np.zeros_like(offers,float)
        for i,tie in enumerate(b.tie):
            row=src[tie]
            z=aux[tag]['rows'][row['id']]
            claims[i]=[code(p[2]) for p in (row['B'],*row['C'],row['G'],row['V'],EMPTY,*row['N'])]
            for j,source in enumerate([sorted(z[0].items(),key=lambda x:-x[1]),z[1] or []]):
                for k,(place,w) in enumerate(source[:3]):
                    offers[i,j,k]=code(place);confidence[i,j,k]=w
        np.savez_compressed(NATIONS/(ds+'.npz'),tie=b.tie,claims=claims,offers=offers,confidence=confidence)
@lru_cache(maxsize=4)
def nationbank(tag):
    with np.load(NATIONS/(tag+'.npz')) as z:return SimpleNamespace(**dict(z))
def nations(ds,b,s):
    db=nationbank(ds if ds in DEV[:2] else 'complete')
    j=np.argsort(db.tie)[np.searchsorted(np.sort(db.tie),b.tie)]
    assert np.array_equal(b.tie,db.tie[j])
    return SimpleNamespace(claims=db.claims[j]*s.ok,offers=db.offers[j]*s.v[:,None,None],confidence=db.confidence[j]*s.v[:,None,None])
if __name__=='__main__':build()
