"""Post-selection diagnostics. Require a fully matched T0 file for each supplementary split."""
from replay import *
from combined import variant
import sklearn, scipy

def paired(s,p,base):
    pts=[tuple(s.P[i,j]) if s.ok[i,j] else None for i,j in enumerate(p)]
    hits=gate.hit_vectors(pts,[{'gt':gt} for gt in s.gt])
    assert np.array_equal(s.hit(p),np.array([hits[t] for t in T]).T)
    ret=summary(s,p,s.hit(base))
    delta=s.hit(p).astype(int)-s.hit(base)
    ret.update(uncertainty(delta,s.group if s.tag=='im2gps3k' else None))
    z,count=np.unique(delta.sum(axis=1),return_counts=True)
    draws=np.random.default_rng(SEED).multinomial(len(delta),count/s.n,size=20000)@z
    ret['macro_ci']=np.percentile(20*draws/s.n,[2.5,97.5]).tolist()
    return ret

def candidate(s):
    h=s.med(C+[X,V])
    a=np.where((s.d(s.A,h)>25)&(s.d(h,X)<750),h,s.A)
    return scale(s,a,rule='redirect',fine=500)

def main():
    data=json.load(gzip.open(sys.argv[1]))
    files=json.load(gzip.open(sys.argv[2]))
    assert json.load(open('freeze.json'))['inputs']=={k:v['hashes'] for k,v in data.items()}
    out={'versions':dict(sklearn=sklearn.__version__,scipy=scipy.__version__,numpy=np.__version__)}
    ids=set()
    with gzip.open('same_input_hits.csv.gz','wt') as f:
        w=csv.writer(f)
        w.writerow(['dataset','row_hash','v3','candidate'])
        for ds,src in data.items():
            current={r['id'] for r in src['rows']}
            assert not ids & current
            ids |= current
            if ds!='yfcc26k':
                extra=files['fp16'][ds]
                assert current==extra['rows'].keys()
                for r in src['rows']:
                    t=extra['rows'][r['id']]
                    assert np.allclose(t[:2],r['gt'],atol=1.e-6,rtol=0) and len(r['Q'])==5
                    r['Q'].append(t[2:])
            s=Split(src,ds)
            p=candidate(s)
            info=out[ds]={'n':s.n,'candidate':paired(s,p,s.base)}
            ref=json.load(open(ds+'_explore.json'))['results']['anchor_plusV_25_redirect']
            for k in ('fixes','breaks','net','acc'):assert ref[k]==info['candidate'][k]
            print(ds,info['candidate']['net'],info['candidate']['macro_ci'],flush=True)
            for i in s.i:
                codes=[''.join(map(str,s.H[i,j[i]].astype(int))) for j in (s.base,p)]
                w.writerow([ds,s.ids[i],*codes])
            if s.hasQ:
                info.update(sha_t0_fp16=extra['sha'],valid_t0=int(s.ok[:,19].sum()))
                q6=s.med([19]+Q)
                candidates={'T0':np.full(s.n,19),'T0_N5':q6,'V3_T0_N5':s.original(q6),
                            'V3_mixed_T0_N5':s.original(s.med(C+[19]+Q))}
                for k,cols in [('T0',C+[19]),('T0_N5',C+[19]+Q),('Q_first',C+Q[:1])]:
                    for x in [False,True]:
                        candidates[k+('_full' if x else '_off')]=scale(s,s.med(cols),x=x,rule='city',fine=500)
                info['results']={k:paired(s,j,s.base) for k,j in candidates.items()}
                info['T0_added_vs_off']=paired(s,candidates['T0_N5_off'],variant(s,True,X))
                info['T0_added_vs_full']=paired(s,candidates['T0_N5_full'],variant(s,True))
                for k,v in info['results'].items():print(ds,k,v['net'],round(v['macro'],4))
            del s
    Path('supplement.json').write_text(json.dumps(out,indent=2))

if __name__=='__main__':main()
