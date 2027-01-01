from paired_policy import *

def test(ds):
    b=data(ds)
    nm=names(ds,b)
    cases={'previous':Sequential(adjustment=0.,protect='off'),
           'full':Sequential(),'majority':Sequential(protect='majority'),
           'no_guard':Sequential(protect='off'),
           'no_SL':Sequential(sl=False),'no_planning':Sequential(protect='off',feedback=False,lookahead=False)}
    items={k:info(ds,b,nm,v) for k,v in cases.items()}
    assert all(np.array_equal(a,z) for a,z in zip(items['previous'][-1],dict(options(ds,b))['floor_mix'][-1]))
    boot=reallocate(ds,b,custom=items)
    print(ds,{k:boot[k]['all5'] for k in items},boot['common_cap_draws'],flush=True)
    return boot

if __name__=='__main__':
    out={}
    for ds in ['yfcc4k',DEV,'yfcc26k']:
        out[ds]=test(ds)
        save('resampled.json',out)
