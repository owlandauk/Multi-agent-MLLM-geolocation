"""Compare single calls with multi-call 7B and the paid verifier. No changes to V selection."""
from evaluate_transfer import *
def results(ds,small):
    key,b,t,r,f=split(ds,small)
    v,x,el=r[-1];off=np.zeros(len(v),bool)
    bank=banks(ds,b,t,f)['all']
    h=hits(bank,v,x)
    src={r['id']:r for r in archive().data[ds]['rows']}
    bare=[]
    for ident in b['ids']:
        row=src[ident];p=xy(row['B'])
        bare.append((haversine(*p,*row['gt']) if p else np.inf)<=T)
    bare=np.array(bare,dtype=int)
    out={}
    for tag,a in dict(medoid6=b['a_hit'],names_only=hits(bank,off,off),no32=hits(bank,v,off),
                      full=h,bare32=b['x_hit'],bare7=bare,v3=b['ref']).items():
        out[tag]=dict(acc=(a.mean(0)*100).round(5).tolist(),vs_bare=paired(a-bare,b['group']),full_minus=paired(h-a,b['group']))
    official=json.loads((DIR/'bare_candidate.json').read_text())[key]
    assert np.allclose(out['full']['acc'],official['accuracy'],rtol=0,atol=.00001)
    print(key,'no32 vs 7B',out['no32']['vs_bare']['pp'],'32B marginal',out['no32']['full_minus']['pp'],
        round(out['no32']['full_minus']['macro'],3),out['no32']['full_minus']['macro95'],flush=True)
    return key,out
if __name__=='__main__':
    verify()
    out=dict(results(ds,small) for ds,small in reversed(SPLITS))
    (DIR/'cost_arms.json').write_text(json.dumps(out,indent=1))
