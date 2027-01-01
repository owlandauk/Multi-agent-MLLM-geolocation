"""One development lock, one application. All results are exploratory on previously inspected archives."""
from round3 import *
import csv, gc
from scipy.stats import binomtest

TRACKS={'solo7':'same_7_sl_step4','v3_inputs':'same_X_soft_sl',
        'mixed_no32':'mix_7_global_soft_0','mixed_full':'mix_X_sl_step1'}
def digest(x):return hashlib.sha256(x.encode()).hexdigest()[:20]
def owners():
    src=ROOT.parents[2]/'cvhci/Dataset/yfcc4k/yfcc4k.txt'
    t={digest(l.split('\t')[1]):digest(l.split('\t')[3]) for l in src.read_text().splitlines()}
    return t
def lock():
    return dict(tracks=TRACKS,primary='solo7 vs V3; secondary solo7 vs 7B_direct and 7B_gate',
                other='No target-side selection. Compare each fixed track to V3 and the matched parent.',
                selection='Exploratory; after three Im2GPS3K rounds, before applying this new suite on YFCC.',
                seed=20261227,inputs={f:sha(TEMP/f) for f in ('replay.json.gz','extra_t0.gz','hypotheses.gz','author.gz')},
                code={f.name:sha(f) for f in ROOT.glob('*.py') if f.stem in ['evaluate_loop','evidence','round3','certify','sequential','fusion']},
                old=codehash(),dev={f:sha(ROOT/f) for f in ['round1_dev.json','round2_dev.json','round3_dev.json','sequential_dev.json']})

def holm(p):
    order=np.argsort(p)
    return np.minimum(1,np.maximum.accumulate(np.asarray(p)[order]*np.arange(len(p),0,-1)))[np.argsort(order)].tolist()
def paired(delta,group):
    # Resample whole photographers. Fold identical group outcomes into multinomial cells.
    idx,num=np.unique(group,return_inverse=True,return_counts=True)[1:]
    g=np.zeros((len(num),5),int)
    np.add.at(g,idx,delta)
    unique,freq=np.unique(np.column_stack([num,g]),axis=0,return_counts=True)
    b=np.random.default_rng(20261227).multinomial(len(num),freq/len(num),size=5000)@unique
    draws=100*b[:,1:]/b[:,:1]
    macro=draws.mean(1)
    delta_pp=100*delta.mean(0)
    # Approximate unstudentized simultaneous band over the five radii in this contrast.
    bound=float(np.percentile(np.max(np.abs(draws-delta_pp),axis=1),95))
    return dict(n=len(delta),groups=len(num),net=delta.sum(0).tolist(),
                pp=delta_pp.round(5).tolist(),macro=float(delta_pp.mean()),
                macro95=np.percentile(macro,[2.5,97.5]).round(5).tolist(),
                ci=np.percentile(draws,[2.5,97.5],axis=0).round(5).tolist(),
                sim_bound=bound,win5=bool((delta_pp>0).all()))
def meta(s,reader):
    if s.tag==DEV:return s.group,{'all':np.ones(s.n,bool)}
    md=load_file('author.gz')[s.tag]
    assert set(md)==set(s.ids)
    author4=owners()
    owners_dev=set(r['group'] for r in reader.data[DEV]['rows'])
    group=np.array([md[k][0] or author4[k] for k in s.ids])
    clean=np.array([md[k][1]==0 for k in s.ids])
    masks={'all':np.ones(s.n,bool)}
    if not clean.all():masks['no_placeholder']=clean
    if s.tag=='yfcc26k':
        masks['no_dev_author']=~np.isin(group,list(owners_dev))
        masks['no_dev_or_4k_author']=~np.isin(group,list(owners_dev|set(author4.values())))
    return group,masks
def evaluate(s,reader):
    group,masks=meta(s,reader)
    print(s.tag,len(np.unique(group)),{k:int(z.sum()) for k,z in masks.items()},flush=True)
    out={}
    for gen in (first,second,cycles,references):
        z=gen(s)
        if s.tag==DEV and gen!=references:
            ref=json.loads((ROOT/('round'+str([first,second,cycles].index(gen)+1)+'_dev.json')).read_text())
            assert recap(s,z)==ref
        assert not out.keys()&z.keys()
        out.update(z)
    seq,cost=sequence(s)
    out.update({'seq_'+k:j for k,j in seq.items()})
    certs=certification(s)
    for k,ref in certs.items():
        key={'mixed_lean':'lean5','T0_lean':'lean6'}.get(k,k)
        assert ref['acc']==summary(s,out[key])['acc']
    matches={k:v for k,v in TRACKS.items() if v in out}
    out.update({k:out[v] for k,v in matches.items()})
    # Identical-candidate ablation removes only the disagreement adjustment.
    if 'solo7' in matches:
        groups=groups_for([],False,True)
        start=scale(s,s.A,x=False,rule='city',fine=500)
        h=scale(s,mbr(s,C,'regional'),x=False,rule='city',fine=500)
        pooled=scale(s,best(s,global_vote(s,groups,'soft',False),C),x=False,rule='city',fine=500)
        free=scale(s,s.A,x=False,rule='off',fine=500)
        for mode in ('mean','sl','yager','dempster'):
            a=combine(s,start,h,groups,mode)
            b=combine(s,a,pooled,groups,mode)
            c=combine(s,b,free,groups,mode,aux=True)
            allow=(s.d(c,V)<750)&s.street[:,V]&((s.supports(V,C,200)>=2)|(s.city[:,G]&(s.d(V,G)<200)))
            out['ablate_'+mode]=np.where(allow,V,c)
        assert np.array_equal(out['ablate_sl'],out['solo7'])
    r=recap(s,out)
    if s.tag==DEV:
        assert recap(s,seq)==json.load(open(ROOT/'sequential_dev.json'))['results']
    print(s.tag,[(k,r[k]['net']) for k in matches],flush=True)
    contrasts=[(k,'V3') for k in matches]+[('solo7','7B_direct'),('solo7','7B_gate'),('solo7','7B_medoid6'),
        ('solo7','single_no_M'),('solo7','ablate_mean'),('ablate_yager','solo7'),('ablate_dempster','ablate_yager'),
        ('mixed_full','mixed_city'),('mixed_no32','mixed_noX'),('mixed_full','mix_X_regional_mean_post'),
        ('v3_inputs','same_X_soft_mean'),('Q3_MBR5_tie','Q3_medoid5'),('7B_MBR5_tie','7B_sample5'),
        ('seq_voi','seq_eig'),('seq_voi','seq_random'),('seq_voi','seq_voi_shuffled'),('seq_voi','seq_prior'),
        ('seq_stop','seq_stop_shuffled'),('seq_stop','seq_all'),('seq_voi','7B_gate'),('seq_voi','7B_direct'),
        ('seq_voi','V3'),('7B_gate','7B_direct'),('single_no_M','7B_direct')]
    audit={'n':s.n,'certs':certs,'sequential':cost,'matches':matches,'results':r,'contrast':{},'sensitivity':{}}
    keys=list(dict.fromkeys(k for pair in contrasts for k in pair if k in out))
    hits={k:s.hit(out[k]).astype(int) for k in keys}
    for subset,mask in masks.items():
        aud=audit['contrast'][subset]={}
        for a,b in contrasts:
            if a in hits and b in hits:
                delta=hits[a]-hits[b]
                aud[a+'__vs__'+b]=paired(delta[mask],group[mask])
        audit['sensitivity'][subset]={k:(100*v[mask].mean(0)).round(6).tolist() for k,v in hits.items()}
    for k in keys:
        v=out[k]
        pts=[tuple(s.P[i,j]) if s.ok[i,j] else None for i,j in enumerate(v)]
        raw=gate.hit_vectors(pts,[{'gt':x} for x in s.gt])
        assert np.array_equal(hits[k],np.array([raw[t] for t in T]).T)
    with gzip.open(ROOT/(s.tag+'_hits.csv.gz'),'wt') as f:
        writer=csv.writer(f)
        writer.writerow(['hashed_id','hashed_group',*masks,*keys])
        for i in s.i:
            writer.writerow([s.ids[i],group[i],*[int(m[i]) for m in masks.values()],
                             *[''.join(map(str,hits[k][i])) for k in keys]])
    dump(s.tag+'_audit.json',audit)
    print(s.tag,'complete',[(k,round(v['saved_pct'],2)) for k,v in certs.items()],flush=True)

if __name__=='__main__':
    dest=ROOT/'locked.json'
    if sys.argv[1]=='freeze':
        if dest.exists():assert json.loads(dest.read_text())==lock()
        else:dump(dest.name,lock())
        print(sha(dest))
    else:
        assert json.loads(dest.read_text())==lock()
        reader=Reader()
        for ds in sys.argv[1:]:
            evaluate(init(reader.split(ds)),reader)
            gc.collect()

