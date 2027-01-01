def evaluate(src,tag):
    for row in src['rows']:
        assert len(row['Q']) in (5,6)
        row['Q']=[p[:2]+[None,None,None] for p in row['Q'][:5]]
    s=init(Split(src,tag))
    s.hasQ=True
    assert s.P.shape==(s.n,19,2)
    result={'n':s.n,'km':T.tolist(),'V3':summary(s,s.base)}
    for fn in (mixed_no32,mixed_full):
        pred=fn(s)
        entry=summary(s,pred)
        entry['strict_five']=min(entry['net'])>0
        points=[tuple(s.P[i,k]) if s.ok[i,k] else None for i,k in enumerate(pred)]
        h=gate.hit_vectors(points,[{'gt':g} for g in s.gt])
        assert np.array_equal(np.array([h[t] for t in T]).T,s.hit(pred))
        result[fn.__name__]=entry
    return result

def main():
    assert __debug__ and digest(JOB/'plan.json')==PLAN_HASH
    plan=json.loads((JOB/'plan.json').read_text())
    assert all(digest(JOB/p)==h for p,h in plan['files'].items())
    if '--control' in sys.argv:
        import gzip
        srcdir=Path(os.environ.get('GEO_ARCHIVE','/private/tmp/geo_research_dec26'))
        with gzip.open(srcdir/'replay.json.gz','rt') as f:src=json.load(f)
        for tag in ('im2gps3k','yfcc4k'):
            ref=json.loads((HERE.parent/(tag+'_audit.json')).read_text())['results']
            data=evaluate(src[tag],tag)
            for k in ('mixed_full','mixed_no32'):
                for field in ('net','acc','fixes','breaks'):assert ref[k][field]==data[k][field]
            print(tag,'locked control passed')
        return
    if '--preflight' in sys.argv:
        print('Frozen CPU evaluator and input plan matched')
        return
    os.chdir(JOB)
    assert Path('run.exit').read_text().strip()=='0'
    scored=json.loads(Path('results.json').read_text())
    assert scored['plan']==PLAN_HASH and scored['protocol']==digest(Path('protocol.json'))
    assert scored['n']==21423
    result=evaluate(score.load_inputs(plan),'yfcc26k')
    assert result['V3']['acc']==scored['V3']['acc']
    result.update(protocol=scored['protocol'],plan=PLAN_HASH,lock=LOCK,evaluator=digest(Path(__file__)))
    for k in ('mixed_no32','mixed_full'):print(k,result[k]['net'],result[k]['macro'],flush=True)
    tmp=HERE/'completed.tmp'
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False))
    tmp.replace(HERE/'mixed.json')

if __name__=='__main__':main()

