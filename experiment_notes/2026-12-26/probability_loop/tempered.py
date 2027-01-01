"""Exploratory second planning pass. Use the same likelihood at planning and update time."""
from evaluate_loop import *
from sequential import state,sensor,entropy
import itertools

def experiment(s):
    cand,ok,d,b0,u=state(s)
    groups=[C[3:],N]
    channels=np.stack([sensor(d,ok,t) for t in (750.,200.)],axis=1)
    def observe(j,count,rows):
        pick=np.array(groups[j])[count]
        obs=np.where(ok[rows],s.D[rows,pick][:,cand],np.inf).argmin(1)
        missing=~s.ok[rows,pick]
        if j:missing|=~s.city[rows,pick]
        obs[missing]=len(cand)
        return obs
    def output(b):return np.array(cand)[(u@b[:,:,None])[:,:,0].argmax(1)]
    def policy(kind,eta,allocation=None):
        b=b0.copy()
        counts=np.zeros((s.n,2),int)
        for t in range(4):
            power=(1./(1+counts)) if eta=='repeat' else np.full(counts.shape,eta)
            w=channels[:,:,:,:-1]**power[:,:,None,None]
            norm=np.maximum(w.sum(axis=3,keepdims=True),1e-12)
            # Keep the original sensor bit-for-bit for the baseline, including exact ties.
            ch=channels if eta==1. else np.concatenate([.85*w/norm,channels[:,:,:,-1:]],axis=3)
            assert np.allclose(ch.sum(3),1)
            if allocation is not None:
                act=(t>=allocation).astype(int)
            else:
                z=ch*b[:,None,:,None]
                if kind=='voi':
                    value=(u[:,None,:,:]@z).max(axis=2).sum(axis=-1)-(u@b[:,:,None])[:,:,0].max(1)[:,None]
                else:value=entropy(z.sum(axis=2))-(b[:,None,:]*entropy(ch)).sum(axis=2)
                act=np.where(counts<np.array([3,5]),value,-np.inf).argmax(1)
            for j in range(2):
                idx=s.i[act==j]
                obs=observe(j,counts[idx,j],idx)
                b[idx]*=ch[idx,j,:,obs]
                b[idx]/=b[idx].sum(1,keepdims=True)
                counts[idx,j]+=1
        return output(b),counts
    result={}
    for eta in [1.,.5,.25,'repeat']:
        fixed=[policy('fixed',eta,np.full(s.n,k))[0] for k in range(4)]
        expected=sum(w*s.hit(p) for w,p in zip([1,4,6,5],fixed))/16.
        for mode in ['voi','eig']:
            p,cnt=policy(mode,eta)
            r=summary(s,p)
            if eta==1.:
                a=json.load(open(ROOT/(s.tag+'_audit.json')))
                assert r['net']==a['results']['seq_'+mode]['net']
            # Randomly permute the realized direct/name count pairs, keeping totals fixed in expectation.
            fr=np.bincount(cnt[:,0],minlength=4)/s.n
            expected_mix=sum(w*s.hit(z) for w,z in zip(fr,fixed))
            r.update(vs_random=float(100*(s.hit(p)-expected).mean()),
                     vs_same_mix=float(100*(s.hit(p)-expected_mix).mean()),
                     mean_direct=float(cnt[:,0].mean()),versus_fixed22=summary(s,p,s.hit(fixed[2]))['macro'])
            result[f'{mode}_{eta}']=r
    return result

if __name__=='__main__':
    reader=Reader()
    answer={}
    for ds in [DEV]+TEST:
        t=experiment(init(reader.split(ds)))
        answer[ds]=t
        print(ds,[(k,*[round(r[f],3) for f in ('macro','vs_random','vs_same_mix','versus_fixed22')]) for k,r in t.items()],flush=True)
        gc.collect()
    dump('tempered.json',answer)

