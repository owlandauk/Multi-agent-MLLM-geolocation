"""A small finite-observation POMDP surrogate, with exactly known update under an assumed model.
Only cached 7B direct/name samples are actions. This is not the visual verification policy.
"""
from fusion import *

def state(s):
    # Fixed three coordinate proposals, plus the greedy geocode and hierarchy if local.
    candidates=[B,C[1],C[2],G,V]
    ok=s.ok[:,candidates].copy()
    ok[:,3]&=s.city[:,G]
    ok[:,4]&=s.street[:,V]|s.city[:,V]
    d=s.D[:,candidates][:,:,candidates]
    for j in range(1,len(candidates)):
        ok[:,j]&=~((d[:,j,:j]<1.e-6)&ok[:,:j]).any(1)
    empty=~ok.any(1)
    ok[empty,0]=True
    a=medfast(s,C[:3])
    p=np.where(s.city[:,G]&(s.d(a,G)<=500),G,a)
    p=np.where((s.street[:,V]|s.city[:,V])&(s.d(a,V)<=200),V,p)
    p=np.where(s.valid(a),p,np.where(s.city[:,G],G,V))
    same=(s.D[s.i,p][:,candidates]<1.e-6)&ok
    anchor=np.where(same.any(1),same.argmax(1),ok.argmax(1))
    prior=ok/ok.sum(1,keepdims=True)
    prior=.5*prior+.5*np.eye(len(candidates))[anchor]
    utility=s.U[:,candidates][:,:,candidates]*ok[:,:,None]
    return candidates,ok,d,prior,utility

def sensor(d,ok,radius):
    # No GT calibration. Symmetric noise floor on viable hypotheses + an abstention.
    k=(.05+.95/(1+(d/radius)**2))*ok[:,None,:]
    prob=.85*k/np.maximum(k.sum(2,keepdims=True),1e-12)
    return np.concatenate([prob,np.full((len(d),d.shape[1],1),.15)],axis=-1)

def entropy(p,axis=-1):
    return -(p*np.log(np.maximum(p,1.e-15))).sum(axis)

def sequence(s):
    cand,ok,d,b0,u=state(s)
    sources=[C[3:],N]
    channels=np.stack([sensor(d,ok,t) for t in (750.,200.)],axis=1)
    options=np.asarray(cand)
    assert np.allclose(channels.sum(3),1)
    def final(b):return options[(u@b[:,:,None])[:,:,0].argmax(1)]
    def scores(b):
        # joint[i,action,state,obs]. Bayes-optimal expected utility after one action.
        z=channels*b[:,None,:,None]
        now=(u@b[:,:,None])[:,:,0].max(1)
        voi=(u[:,None,:,:]@z).max(axis=2).sum(axis=-1)-now[:,None]
        assert voi.min()>-1e-6
        eig=entropy(z.sum(axis=2))-(b[:,None,:]*entropy(channels)).sum(axis=2)
        return voi,eig
    def execute(policy,cap=4,charge=None,schedule=None):
        b=b0.copy()
        counts=np.zeros((s.n,2),int)
        running=np.ones(s.n,bool)
        gen=np.random.default_rng(20261227)
        for t in range(cap):
            if policy in ('voi','eig'):
                value,info=scores(b)
                q=value if policy=='voi' else info
            elif policy=='random':q=gen.random((s.n,2))
            else:q=np.broadcast_to([1.,0.] if policy=='direct' else [0.,1.],(s.n,2))
            q=np.where(counts<np.array([3,5]),q,-np.inf)
            chosen=q.argmax(1)
            if schedule is not None:chosen=schedule[:,t]
            if charge is not None:running&=q.max(1)>charge
            rows=s.i[running]
            if not len(rows):break
            for j,available in enumerate(sources):
                ind=rows[chosen[rows]==j]
                if not len(ind):continue
                pick=np.asarray(available)[counts[ind,j]]
                # Only reveal the current action after both the choice and the stop test.
                dist=s.D[ind,pick][:,cand]
                obs=np.where(ok[ind],dist,np.inf).argmin(1)
                missing=~s.ok[ind,pick]|(~s.city[ind,pick] if j==1 else False)
                obs[missing]=len(cand)
                b[ind]*=channels[ind,j,:,obs]
                b[ind]/=b[ind].sum(1,keepdims=True)
                counts[ind,j]+=1
        return final(b),counts
    out={'prior':final(b0)}
    costs={}
    for policy in ('voi','eig','random','direct','name','stop','all'):
        key=policy
        pp,c=execute('voi' if policy in ('stop','all') else policy,
                     8 if policy in ('stop','all') else 4, .003 if policy=='stop' else None)
        out[key]=pp
        costs[key]=dict(mean_actions=float(c.sum()/s.n),actions_by_type=c.sum(0).tolist(),
                        histogram=np.bincount(c.sum(1),minlength=9).tolist())
        # Shuffle exact allocation among images. A batch-level matched-cost control.
        if key in ('voi','stop'):
            perm=c[np.random.default_rng(20261227).permutation(s.n)]
            b=b0.copy()
            for j,available in enumerate(sources):
                for i,col in enumerate(available):
                    idx=s.i[perm[:,j]>i]
                    obs=np.where(ok[idx],s.D[idx,col][:,cand],np.inf).argmin(1)
                    obs[~s.ok[idx,col]|(~s.city[idx,col] if j==1 else False)]=len(cand)
                    b[idx]*=channels[idx,j,:,obs]
                    b[idx]/=b[idx].sum(1,keepdims=True)
            out[key+'_shuffled']=final(b)
            costs[key+'_shuffled']=costs[key]
    return out,costs

