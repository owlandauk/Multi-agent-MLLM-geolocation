"""Small cohort replay. Rebuild all batch-dependent lookups, no validation labels for inference."""
from locked25 import *
from groups12 import slice12
from scenarios14 import groups
from gaz import place
from collections import defaultdict, Counter

@lru_cache(maxsize=1)
def source26():
    raw=json.load(gzip.open(ref.ROOT.parent/'geo_research_dec26'/'replay.json.gz'))
    src={r['tie']:[r['B'],*r['C'],r['G']] for r in raw['yfcc26k']['rows']}
    return [src[tie] for tie in cohort7('original').tie]
def maps26(b,idx):
    # This lookup uses only the seven unconditional responses.
    rows=[source26()[j] for j in idx]
    gaz=defaultdict(Counter)
    pairs=defaultdict(Counter)
    for row in rows:
        for j,sample in enumerate(row):
            p=place(sample[3]);c=country(sample)
            if j==6 and sample[4] not in CITY_LEVEL:continue
            if p and c and xy(sample):
                (gaz if j==6 else pairs)[p,c][xy(sample)]+=1
    def resolve(bank,n):
        out=np.full((len(idx),14,2),np.nan)
        for i,row in enumerate(rows):
            for j,o in enumerate(row[:6]):
                item=bank[place(o[3]),country(o)]
                if not item:continue
                best=item.most_common(1)[0][0]
                cnt=sum(m for pos,m in item.items() if haversine(*best,*pos)<100)
                if cnt>=max(n,.8*sum(item.values())):out[i,j]=best
        out[~np.isfinite(b.P[:,:6,0]).all(1),6:]=np.nan
        out[:,:6]=np.where(np.isfinite(b.P[:,:6,0])[:,:,None],out[:,:6],np.nan)
        return out
    names=geoinfo('original').named[idx].copy()
    names[:,6:]=''
    return SimpleNamespace(named=names),resolve(gaz,1),resolve(pairs,5)
def prep26():
    src=cohort7('original'); p,u,_=forecast('original')
    dest=DATA/'batch26';dest.mkdir(exist_ok=True)
    identity=ver25()
    for j,idx in enumerate(groups()):
        b=slice12(src,idx)
        with np.load(DATA/'scenarios14'/f'{j}.npz') as raw:
            assert str(raw['model'])==ver13() and np.array_equal(idx,raw['idx'])
            prior=updated(b,p[idx])
            assert np.allclose(prior,raw['post'])
            t=raw['t']
        inputs=maps26(b,idx)
        names=geoinfo('original').named[idx]
        base=branch21(b,bybranch(b,revised(b,t,names),names,1,1),1,1)
        result=enhanced(b,base,inputs)
        np.savez_compressed(dest/f'{j}.npz',idx=idx,t=result,base=base,g=inputs[1],h=inputs[2],post=prior,model=identity)
        print(j,len(idx),flush=True)

def batches():
    src=cohort7('original');p,u,_=forecast('original')
    identity=ver25()
    for j,idx in enumerate(groups()):
        b=slice12(src,idx)
        with np.load(DATA/'batch26'/f'{j}.npz') as r:
            assert np.array_equal(idx,r['idx']) and str(r['model'])==identity
            t=r['t'];base=r['base'];post=r['post']
            geo_names=geoinfo('original').named[idx].copy();geo_names[:,6:]=''
            inputs=SimpleNamespace(named=geo_names),r['g'],r['h']
        yield b,idx,inputs,base,t,post,u[idx]
def assess26():
    rows=[]
    for b,idx,inputs,base,t,p,u in batches():
        q,now,n=route22(b,p,u);z,_,nn=route25(b,p,u)
        assert np.array_equal(nn,n)
        i=b.i
        coords=arcs25(b)
        x=np.concatenate([b.hit,(geo(inputs[1][:,:6],b.gt[:,None])[:,:,None]<=RADII),
                          (geo(coords,b.gt[:,None])[:,:,None]<=RADII)],1)
        t2=np.where((t==6)&np.isfinite(coords[:,:,0]).T,20+np.arange(4)[:,None],t)
        def val(key,arm):
            return x[i,simulate(b,arm,key,n)]
        full=val(q,t)
        c11=b.hit[i,decide(visible(b))]
        simple=immediate(b,True,True)+5*first_wave(b)
        a=np.stack([(full-b.med).sum(0),(full-c11).sum(0),(full-val(now,t)).sum(0),
                    (full-val(simple,t)).sum(0),(val(z,t)-full).sum(0),(val(q,t2)-full).sum(0)])
        rows.append(a)
    y=np.stack(rows)
    print('200km margins',y[:,0,2])
    for key,v in zip(['vs8','vsC11','lookahead','vs simple','calibrated','arc'],y.transpose(1,0,2)):
        z=v.sum(1)
        print(key,v.sum(0),int((z>0).sum()),int((z<0).sum()),'200 wins',int((v[:,2]>0).sum()))
if __name__=='__main__':
    if 'prep' in sys.argv:prep26()
    assess26()
